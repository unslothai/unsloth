# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Listing a cached pipeline must not probe a share that model_index.json names as a component."""

import json
import sys
import types
from pathlib import Path

import pytest

if "structlog" not in sys.modules:

    class _DummyLogger:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    sys.modules["structlog"] = types.SimpleNamespace(
        BoundLogger = _DummyLogger,
        get_logger = lambda *args, **kwargs: _DummyLogger(),
    )

from hub.utils import inventory_scan as scan


def _snapshot(
    tmp_path,
    manifest,
    with_weights = True,
):
    (tmp_path / "model_index.json").write_text(json.dumps(manifest))
    if with_weights:
        (tmp_path / "transformer").mkdir()
        (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
    return tmp_path


@pytest.mark.parametrize(
    "key", [r"\\evil.example\share\transformer", "//evil.example/share/transformer"]
)
def test_share_component_key_is_never_probed(tmp_path, monkeypatch, key):
    root = _snapshot(
        tmp_path, {"_class_name": "P", key: ["diffusers", "X"], "transformer": ["diffusers", "X"]}
    )
    touched = []
    for name in ("is_dir", "iterdir", "is_file", "exists", "stat"):
        real = getattr(Path, name)

        def spy(
            self,
            *a,
            _real = real,
            **k,
        ):
            touched.append(str(self))
            return _real(self, *a, **k)

        monkeypatch.setattr(Path, name, spy)
    assert scan._manifest_denoiser_components(root) == ("transformer",)
    scan.snapshot_pipeline_missing_denoiser(root)
    assert not [t for t in touched if "evil.example" in t]


def test_plain_components_still_judged(tmp_path):
    manifest = {"_class_name": "P", "transformer": ["diffusers", "X"], "vae": ["diffusers", "Y"]}
    assert scan._manifest_denoiser_components(_snapshot(tmp_path, manifest)) == ("transformer",)
    assert scan.snapshot_pipeline_missing_denoiser(tmp_path) is False
    (tmp_path / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
    assert scan.snapshot_pipeline_missing_denoiser(tmp_path) is True
