# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX Z-Image releases its text encoder once a prompt's embeddings are materialized (kill switch:
UNSLOTH_DIFFUSION_MLX_RELEASE_TE=0); a new prompt reloads it from a snapshot, a cached prompt does not."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from core.inference import mlx_diffusion_backend as mb


class _Model:
    def __init__(self) -> None:
        self.text_encoder = object()
        self.encodes: list[str] = []

        def _encode(*, prompt, negative_prompt, guidance):
            assert self.text_encoder is not None, "encoded without a text encoder"
            self.encodes.append(prompt)
            return (f"emb:{prompt}", None)

        self._encode_prompts = _encode


def _rig(monkeypatch):
    runtime = mb.MfluxRuntime()
    events: list[str] = []

    def _materialize(value):
        events.append(f"eval:{value[0]}")

    def _release(model):
        events.append("release")
        model.text_encoder = None
        return True

    def _restore(model):
        events.append("restore")
        model.text_encoder = object()

    monkeypatch.setattr(runtime, "materialize", _materialize)
    monkeypatch.setattr(runtime, "release_text_encoder", _release)
    monkeypatch.setattr(runtime, "restore_text_encoder", _restore)
    return runtime, events


def _encode(model, prompt):
    return model._encode_prompts(prompt = prompt, negative_prompt = None, guidance = 0.0)


def test_text_encoder_released_after_materialized_encode_and_reloaded_only_for_a_new_prompt(
    monkeypatch,
):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_RELEASE_TE", raising = False)
    runtime, events = _rig(monkeypatch)
    model = _Model()
    runtime.cache_text_encodings(model)

    assert _encode(model, "a") == ("emb:a", None)
    assert model.text_encoder is None
    assert events == ["eval:emb:a", "release"]

    assert _encode(model, "a") == ("emb:a", None)  # cached: no reload
    assert events == ["eval:emb:a", "release"]

    assert _encode(model, "b") == ("emb:b", None)
    assert events[2:] == ["restore", "eval:emb:b", "release"]
    assert model.encodes == ["a", "b"]
    assert model.text_encoder is None


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_kill_switch_keeps_the_text_encoder_resident(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_RELEASE_TE", value)
    runtime, events = _rig(monkeypatch)
    model = _Model()
    encoder = model.text_encoder
    runtime.cache_text_encodings(model)
    _encode(model, "a")
    _encode(model, "b")
    assert events == []
    assert model.text_encoder is encoder
    assert model.encodes == ["a", "b"]


def test_a_failed_reload_caches_nothing(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_RELEASE_TE", raising = False)
    runtime, _events = _rig(monkeypatch)

    def _boom(model):
        raise OSError("snapshot gone")

    model = _Model()
    runtime.cache_text_encodings(model)
    _encode(model, "a")
    monkeypatch.setattr(runtime, "restore_text_encoder", _boom)
    with pytest.raises(OSError):
        _encode(model, "b")
    assert model.encodes == ["a"]


def test_release_writes_one_snapshot_and_restore_rebuilds_the_quantized_encoder(
    monkeypatch, tmp_path
):
    """The real release / restore against stub mlx / mflux modules: one snapshot write, same bits on reload."""
    saved: list[str] = []
    quantized: list[int] = []
    loaded: list[str] = []

    core = types.ModuleType("mlx.core")
    core.eval = lambda *a, **k: None
    core.synchronize = lambda: None
    core.clear_cache = lambda: None

    def _save(path, arrays):
        saved.append(path)
        Path(path).write_bytes(b"st")

    core.save_safetensors = _save
    utils = types.ModuleType("mlx.utils")
    utils.tree_flatten = lambda params: list(params.items())
    nn = types.ModuleType("mlx.nn")
    nn.quantize = lambda module, group_size, bits, class_predicate: quantized.append(bits)
    mlx = types.ModuleType("mlx")
    mlx.core, mlx.utils, mlx.nn = core, utils, nn

    class _TextEncoder:
        def parameters(self):
            return {"w": 1}

        def load_weights(self, path):
            loaded.append(path)

    te_mod = types.ModuleType("mflux.models.z_image.model.z_image_text_encoder.text_encoder")
    te_mod.TextEncoder = _TextEncoder
    for name, mod in {
        "mlx": mlx,
        "mlx.core": core,
        "mlx.utils": utils,
        "mlx.nn": nn,
        "mflux.models.z_image.model.z_image_text_encoder.text_encoder": te_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    snapshot = tmp_path / "unsloth_text_encoder_q8.safetensors"
    model = types.SimpleNamespace(
        text_encoder = _TextEncoder(), _unsloth_te_bits = 8, _unsloth_te_snapshot = str(snapshot)
    )
    runtime = mb.MfluxRuntime()
    assert runtime.release_text_encoder(model) is True
    assert model.text_encoder is None and snapshot.exists()
    runtime.restore_text_encoder(model)
    assert isinstance(model.text_encoder, _TextEncoder)
    assert quantized == [8] and loaded == [str(snapshot)]
    assert runtime.release_text_encoder(model) is True
    assert len(saved) == 1, "the snapshot is written once and reused"

    # A model built without a snapshot path (no release support) keeps its encoder.
    plain = types.SimpleNamespace(text_encoder = _TextEncoder())
    assert runtime.release_text_encoder(plain) is False
    assert plain.text_encoder is not None


def test_snapshot_path_follows_the_linked_base_revision(tmp_path):
    model_dir = tmp_path / "converted"
    model_dir.mkdir()
    old, new = tmp_path / "rev_old" / "text_encoder", tmp_path / "rev_new" / "text_encoder"
    old.mkdir(parents = True)
    new.mkdir(parents = True)
    (model_dir / "text_encoder").symlink_to(old, target_is_directory = True)
    first = mb._te_snapshot_path(str(model_dir), 8)
    assert first == mb._te_snapshot_path(str(model_dir), 8)
    assert first != mb._te_snapshot_path(str(model_dir), None)
    (model_dir / "text_encoder").unlink()
    (model_dir / "text_encoder").symlink_to(new, target_is_directory = True)
    assert mb._te_snapshot_path(str(model_dir), 8) != first


def test_a_failed_snapshot_write_keeps_the_encoder(monkeypatch, tmp_path):
    core = types.ModuleType("mlx.core")

    def _save(path, arrays):
        Path(path).write_bytes(b"partial")
        raise OSError("No space left on device")

    core.save_safetensors = _save
    utils = types.ModuleType("mlx.utils")
    utils.tree_flatten = lambda params: list(params.items())
    mlx = types.ModuleType("mlx")
    mlx.core, mlx.utils = core, utils
    for name, mod in {"mlx": mlx, "mlx.core": core, "mlx.utils": utils}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    encoder = types.SimpleNamespace(parameters = lambda: {"w": 1})
    snapshot = tmp_path / "unsloth_text_encoder_q8.safetensors"
    model = types.SimpleNamespace(
        text_encoder = encoder, _unsloth_te_bits = 8, _unsloth_te_snapshot = str(snapshot)
    )
    runtime = mb.MfluxRuntime()
    assert runtime.release_text_encoder(model) is False
    assert model.text_encoder is encoder
    assert model._unsloth_te_snapshot is None
    assert list(tmp_path.iterdir()) == []
