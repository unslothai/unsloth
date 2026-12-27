# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - any import failure means "not usable here", so stub it
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))

from core.inference import diffusion_families, inference, media_locality, stt_sidecar  # noqa: E402
from core.systemone import laya_runtime  # noqa: E402
from utils.datasets import remote_images  # noqa: E402
from utils.hardware import hardware  # noqa: E402
from utils.models import model_config  # noqa: E402

# A leftover stub skips tests.
for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

HOST = "evil.example"
SHARES = [
    rf"\\{HOST}\share\x",
    f"//{HOST}/share/x",
    rf"\\?\UNC\{HOST}\share\x",
    rf"\??\UNC\{HOST}\share\x",
    f"/??/UNC/{HOST}/share/x",
    rf"\\?\GLOBALROOT\Device\Mup\{HOST}\share\x",
    rf"\\.\C:\..\UNC\{HOST}\share\x",
    rf"\\.\UNC\localhost\..\{HOST}\share\x",
]


@pytest.fixture
def reached(monkeypatch):
    monkeypatch.setattr(remote_images, "_WINDOWS", True)
    monkeypatch.delenv(remote_images.ALLOW_PRIVATE_ENV, raising = False)
    seen = []
    for name in ("is_dir", "is_file", "exists", "stat", "iterdir"):
        real = getattr(Path, name)

        def probe(
            self,
            *args,
            _real = real,
            _name = name,
            **kwargs,
        ):
            if HOST not in str(self):
                return _real(self, *args, **kwargs)
            seen.append(str(self))
            if _name in ("stat", "iterdir"):
                raise FileNotFoundError(str(self))
            return False

        monkeypatch.setattr(Path, name, probe)
    return seen


def _component(
    folder: Path,
    shard = None,
    stem = "diffusion_pytorch_model",
):
    folder.mkdir(parents = True, exist_ok = True)
    (folder / "config.json").write_text("{}")
    (folder / f"{stem}.safetensors").write_bytes(b"x")
    if shard is not None:
        index = {"weight_map": {"w": shard}}
        (folder / f"{stem}.safetensors.index.json").write_text(json.dumps(index))
    return folder


def _manifest(
    root: Path,
    name = "model_index.json",
    **components,
):
    (root / name).write_text(json.dumps({"_class_name": "P", **components}))
    return root


@pytest.mark.parametrize("share", SHARES)
def test_component_name(tmp_path, reached, share):
    _manifest(tmp_path, **{share: ["diffusers", "X"]})
    assert media_locality._pipeline_components_present(tmp_path) is False
    assert not reached


@pytest.mark.parametrize("share", SHARES)
def test_shard_name(tmp_path, reached, share):
    _component(tmp_path / "transformer", share)
    _manifest(tmp_path, transformer = ["diffusers", "X"])
    assert media_locality._pipeline_components_present(tmp_path) is False
    assert not reached


@pytest.mark.parametrize("share", SHARES)
@pytest.mark.parametrize("field", ["subfolder", "revision"])
def test_hosted_component_fields(tmp_path, reached, monkeypatch, share, field):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    spec = {"pretrained_model_name_or_path": str(tmp_path), field: share}
    if field == "revision":
        spec["pretrained_model_name_or_path"] = "org/repo"
    _manifest(tmp_path, "modular_model_index.json", vae = ["diffusers", "X", spec])
    assert media_locality._pipeline_components_present(tmp_path) is False
    assert not reached


@pytest.mark.parametrize("share", SHARES)
def test_hosted_repo(tmp_path, reached, share):
    spec = {"pretrained_model_name_or_path": share}
    _manifest(tmp_path, "modular_model_index.json", vae = ["diffusers", "X", spec])
    complete = diffusion_families.local_pipeline_components_are_complete
    assert complete(tmp_path, "modular_model_index.json") is False
    assert not reached


@pytest.mark.parametrize("share", SHARES)
def test_names_the_loader_reads_but_the_check_skips(tmp_path, reached, share):
    complete = diffusion_families.local_pipeline_components_are_complete
    _component(tmp_path / "vae")
    vae = ["diffusers", "AutoencoderKL"]
    assert complete(_manifest(tmp_path, vae = vae), "model_index.json") is True
    hosted = [*vae, {"pretrained_model_name_or_path": share}]
    assert complete(_manifest(tmp_path, vae = hosted), "model_index.json") is False
    assert complete(_manifest(tmp_path, vae = vae, **{share: [1, "X"]}), "model_index.json") is False
    assert not reached


@pytest.mark.parametrize(
    "path", [r"\\?\C:\models", r"\\?\Volume{1b3b}\models", r"C:\models", "org/repo"]
)
def test_local_spellings_are_not_shares(reached, path):
    assert remote_images.is_network_share(path) is False


@pytest.mark.parametrize("share", SHARES)
def test_checkpoint_index_readers(tmp_path, reached, monkeypatch, share):
    _component(tmp_path, f"{share}.safetensors", "model")
    monkeypatch.setattr(model_config, "clef_folder_kind", lambda _folder: "merged")
    assert inference._complete_local_safetensors_bytes(tmp_path) is None
    assert hardware._stored_checkpoint_bytes(str(tmp_path)) is None
    assert laya_runtime._clef_complete(tmp_path) is False
    assert stt_sidecar._snapshot_is_complete(tmp_path) is False
    assert not reached


def test_a_complete_pipeline_still_reads_as_present(tmp_path, reached):
    _component(tmp_path / "transformer", "diffusion_pytorch_model.safetensors")
    _component(tmp_path / "vae")
    _manifest(tmp_path, transformer = ["diffusers", "X"], vae = ["diffusers", "Y"])
    assert media_locality._pipeline_components_present(tmp_path) is True
    size = os.path.getsize(tmp_path / "vae" / "diffusion_pytorch_model.safetensors")
    assert inference._complete_local_safetensors_bytes(tmp_path / "vae") == size
