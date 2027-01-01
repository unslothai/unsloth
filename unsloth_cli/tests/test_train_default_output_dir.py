# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import unsloth_cli.commands.train as train_module  # noqa: E402


class _SavingTrainer:
    is_vlm = False
    training_thread = None

    def __init__(self):
        self.output_dirs = []
        self.requested = []
        self.loads = 0

    def load_model(self, **kwargs):
        self.loads += 1
        return True

    def prepare_model_for_training(self, **kwargs):
        return True

    def load_and_format_dataset(self, **kwargs):
        return [], None

    def start_training(self, **kwargs):
        from utils.paths import ensure_dir, resolve_output_dir

        self.requested.append(kwargs.get("output_dir"))
        output_dir = resolve_output_dir(kwargs.get("output_dir"))
        ensure_dir(output_dir)
        (output_dir / "adapter_config.json").write_text(
            '{"base_model_name_or_path": "unsloth/Qwen3-0.6B", "peft_type": "LORA", "r": 16}',
            encoding = "utf-8",
        )
        (output_dir / "adapter_model.safetensors").write_bytes(b"\0")
        self.output_dirs.append(output_dir)
        return True

    def get_training_progress(self):
        return SimpleNamespace(error = None, is_completed = True)


def _train(monkeypatch, trainer, *args):
    monkeypatch.setattr(train_module, "_create_cli_trainer", lambda *a: trainer)
    monkeypatch.setattr(
        train_module, "_dataset_modalities", lambda *args: (False, False), raising = False
    )
    app = typer.Typer()
    app.command()(train_module.train)
    return CliRunner().invoke(
        app,
        ["--model", "unsloth/Qwen3-0.6B", "--dataset", "yahma/alpaca-cleaned", *args],
    )


def test_default_runs_get_their_own_listed_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    clock = iter([1000, 2000])
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: next(clock)))
    trainer = _SavingTrainer()

    assert _train(monkeypatch, trainer).exit_code == 0
    assert _train(monkeypatch, trainer).exit_code == 0

    from utils.models.checkpoints import scan_checkpoints
    from utils.paths import outputs_root

    first, second = trainer.output_dirs
    assert first != second
    assert first.parent == outputs_root() and second.parent == outputs_root()
    listed = {Path(entry[1][0][1]) for entry in scan_checkpoints()}
    assert listed == {first, second}


def test_explicit_output_dir_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    trainer = _SavingTrainer()

    assert _train(monkeypatch, trainer, "--output-dir", "my_run").exit_code == 0

    from utils.paths import outputs_root

    assert trainer.output_dirs == [outputs_root() / "my_run"]


def test_explicit_outputs_is_not_treated_as_default(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    trainer = _SavingTrainer()

    assert _train(monkeypatch, trainer, "--output-dir", "./outputs").exit_code == 0

    assert trainer.requested == ["outputs"]


@pytest.mark.parametrize("output_dir", ["elsewhere", "../elsewhere"])
def test_output_dir_outside_outputs_is_refused_before_the_model_load(
    tmp_path, monkeypatch, output_dir
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(train_module, "_should_use_mlx_backend_for_cli", lambda: False)
    if output_dir == "elsewhere":
        output_dir = str(tmp_path / "elsewhere")
    trainer = _SavingTrainer()

    result = _train(monkeypatch, trainer, "--output-dir", output_dir)

    assert result.exit_code == 2
    assert "--output-dir" in result.output
    assert trainer.loads == 0


def test_mlx_keeps_an_output_dir_outside_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(train_module, "_should_use_mlx_backend_for_cli", lambda: True)
    trainer = _SavingTrainer()
    started = []
    monkeypatch.setattr(trainer, "start_training", lambda **kw: started.append(kw) or True)

    result = _train(monkeypatch, trainer, "--output-dir", str(tmp_path / "elsewhere"))

    assert result.exit_code == 0
    assert [kw["output_dir"] for kw in started] == [str(tmp_path / "elsewhere")]


def test_runs_started_in_the_same_second_get_separate_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: 1000))
    trainer = _SavingTrainer()

    assert _train(monkeypatch, trainer).exit_code == 0
    assert _train(monkeypatch, trainer).exit_code == 0

    first, second = trainer.output_dirs
    assert first != second
    assert first.name.endswith("_1000") and second.name.endswith("_1001")


class _AgentStore:
    def __init__(self):
        self.values = {}

    def check(self, keys):
        return all(key in self.values for key in keys)

    def set(self, key, value):
        self.values[key] = value.encode()

    def get(self, key):
        return self.values[key]


def test_torchrun_ranks_take_rank_zeros_reserved_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    # Two nodes: different launchers and clocks, one agent store.
    clock = iter([1000, 1048])
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: next(clock)))
    store = _AgentStore()
    monkeypatch.setattr(train_module, "_torch_launch_store", lambda rank: store)
    trainer = _SavingTrainer()

    for rank in ("0", "1"):
        monkeypatch.setenv("RANK", rank)
        assert _train(monkeypatch, trainer).exit_code == 0

    first, second = trainer.output_dirs
    assert first == second
    assert first.name.endswith("_1000")


def test_stale_world_size_without_a_rank_still_reserves_per_run(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("PMI_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "8")
    for name in ("RANK", "PMI_RANK", "MLX_RANK", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: 1000))
    trainer = _SavingTrainer()

    assert _train(monkeypatch, trainer).exit_code == 0
    assert _train(monkeypatch, trainer).exit_code == 0

    first, second = trainer.output_dirs
    assert first != second


def test_launches_without_a_store_reserve_on_rank_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    for name in ("RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "0")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    monkeypatch.delenv("TORCHELASTIC_USE_AGENT_STORE", raising = False)
    # Two launches whose rank 0 starts in the same second.
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: 1000))
    trainer = _SavingTrainer()

    assert _train(monkeypatch, trainer).exit_code == 0
    assert _train(monkeypatch, trainer).exit_code == 0

    first, second = trainer.output_dirs
    assert first != second


def test_torch_ranks_without_a_store_share_the_launcher_folder(tmp_path, monkeypatch):
    import psutil

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("MASTER_ADDR", raising = False)
    # Each rank finishes its model load at a different second; the launcher started once.
    clock = iter([1000, 1048])
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: next(clock)))
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(create_time = lambda: 900.5))
    trainer = _SavingTrainer()

    for rank in ("0", "1"):
        monkeypatch.setenv("RANK", rank)
        assert _train(monkeypatch, trainer).exit_code == 0

    first, second = trainer.output_dirs
    assert first == second
    assert first.name.endswith("_900")


def test_env_launch_ranks_share_rank_zeros_folder_and_port(tmp_path, monkeypatch):
    import socket

    import torch.distributed as dist

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("TORCHELASTIC_USE_AGENT_STORE", raising = False)
    clock = iter([1000, 1048])
    monkeypatch.setattr(train_module, "time", SimpleNamespace(time = lambda: next(clock)))
    trainer = _SavingTrainer()

    for rank in ("0", "1"):
        monkeypatch.setenv("RANK", rank)
        assert _train(monkeypatch, trainer).exit_code == 0

    first, second = trainer.output_dirs
    assert first == second
    assert first.name.endswith("_1000")
    # init_process_group's env:// store must still bind rank 0's port next to the one above.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    dist.init_process_group("gloo", rank = 0, world_size = 1)
    try:
        assert dist.get_world_size() == 1
    finally:
        dist.destroy_process_group()
