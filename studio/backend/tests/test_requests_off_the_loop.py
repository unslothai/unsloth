# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Slow steps of a request run in a thread, so that the chats keep streaming."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


def _recorder(
    threads,
    name,
    answer = None,
):
    def call(*_args, **_kwargs):
        threads[name] = threading.get_ident()
        return answer

    return call


def test_an_image_training_start_checks_the_machine_in_a_thread(tmp_path, monkeypatch):
    import routes.training as tr
    from core.training import (
        diffusion_block_swap,
        diffusion_checkpoint,
        diffusion_lora_trainer,
        diffusion_train_common as common,
    )
    from models.training import DiffusionTrainingStartRequest

    threads: dict[str, int] = {}
    order = [
        "h3_train_unsupported_reason",
        "training_precision_preflight_error",
        "block_swap_start_error",
        "training_pipeline_import_error",
        "identity_for_config",
    ]
    for owner, name in zip(
        (common, common, diffusion_block_swap, common, diffusion_checkpoint), order
    ):
        monkeypatch.setattr(owner, name, _recorder(threads, name))
    monkeypatch.setattr(
        common,
        "_assert_trusted_base_model",
        lambda *_a, **_k: (_ for _ in ()).throw(
            ValueError(str(threads.setdefault("trusted", threading.get_ident())))
        ),
    )
    cfg = SimpleNamespace(
        resolved_family = "sdxl", base_precision = "fp16", resume_from_checkpoint = str(tmp_path)
    )
    monkeypatch.setattr(
        diffusion_lora_trainer,
        "_config_from_dict",
        lambda _config: SimpleNamespace(normalized = lambda: cfg),
    )
    monkeypatch.setattr(diffusion_checkpoint, "resolve_resume_dir", lambda path: path)
    monkeypatch.setattr(tr, "_preflight_diffusion_resume", lambda *_a, **_k: None)
    monkeypatch.setattr(tr, "_resolve_diffusion_data_dir", lambda raw: Path(raw))
    monkeypatch.setattr(tr, "validate_job_paths", lambda _config: None)
    monkeypatch.setattr(
        tr, "get_training_backend", lambda: SimpleNamespace(is_training_active = lambda: False)
    )
    body = DiffusionTrainingStartRequest(base_model = "org/sdxl", data_dir = "d", output_dir = "run")

    with pytest.raises(tr.HTTPException) as refused:
        asyncio.run(tr.start_diffusion_training(body, current_subject = "t", via_api_key = False))
    assert refused.value.status_code == 400
    assert list(threads) == [*order, "trusted"]
    assert threading.get_ident() not in threads.values()


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_a_file_given_by_path_is_read_in_a_thread(tmp_path, monkeypatch, kind):
    pytest.importorskip("fastmcp")
    from studio_mcp import inputs

    caller = SimpleNamespace(reads_host_files = True)
    data = b"\x89PNG\r\n\x1a\n" + b"0" * 16
    file = tmp_path / "picture.png"
    file.write_bytes(data)
    threads: dict[str, int] = {}
    real = Path.read_bytes

    def read_bytes(self):
        threads["read"] = threading.get_ident()
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    if kind == "image":
        image = inputs.ImageInput(path = str(file))
        assert asyncio.run(inputs.resolve_image(caller, image)) == (data, "image/png")
    else:

        async def upload(_caller, sent, name):
            assert (sent, name) == (data, "picture.png")
            return "id"

        monkeypatch.setattr(inputs, "upload_audio", upload)
        audio = inputs.AudioInput(path = str(file))
        assert asyncio.run(inputs.audio_ref(caller, audio)) == {"input_id": "id"}
    assert threads["read"] != threading.get_ident()

    with pytest.raises(inputs.ToolError, match = "Cannot read"):
        asyncio.run(
            inputs.resolve_image(caller, inputs.ImageInput(path = str(tmp_path / "none.png")))
        )
