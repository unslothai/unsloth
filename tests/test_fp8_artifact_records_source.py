# SPDX-License-Identifier: AGPL-3.0-only
"""A load_in_fp8 artifact names the 16-bit checkpoint it was converted from (unsloth_fp8_source.json), so
save_pretrained_merged merges into those weights instead of reading torchao FP8 tensors as 16-bit weights.
Artifacts converted before the record existed get it on their next load. Nothing is downloaded or loaded."""

from __future__ import annotations

import json
import os
import types

import pytest

loader_utils = pytest.importorskip("unsloth.models.loader_utils")


@pytest.fixture
def cache(monkeypatch, tmp_path):
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: types.SimpleNamespace(architectures = ["LlamaForCausalLM"])),
    )
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("revision", [None, "v1.0"])
def test_reused_artifact_gets_its_source_recorded(cache, monkeypatch, revision):
    import transformers

    calls = []
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **k: calls.append(a) or pytest.fail("loaded"),
    )
    # First call: find the artifact name without converting (the conversion is stubbed to fail loudly).
    names = []
    real_isdir = os.path.isdir

    def isdir(path):
        if str(path).startswith(str(cache)) and "-fp8-" in os.path.basename(str(path)):
            names.append(str(path))
            os.makedirs(path, exist_ok = True)
        return real_isdir(path)

    monkeypatch.setattr(loader_utils.os.path, "isdir", isdir)
    artifact = loader_utils._offline_quantize_to_fp8("org/model", "row", revision = revision)
    assert artifact in names and not calls
    with open(os.path.join(artifact, loader_utils.FP8_SOURCE_FILE)) as f:
        assert json.load(f) == {"model_name": "org/model", "revision": revision}


def test_local_source_is_recorded_as_an_absolute_path(cache, tmp_path):
    artifact = tmp_path / "art"
    artifact.mkdir()
    loader_utils._record_fp8_source(str(artifact), os.path.abspath("some/local/dir"), None)
    with open(artifact / loader_utils.FP8_SOURCE_FILE) as f:
        assert json.load(f)["model_name"] == os.path.abspath("some/local/dir")


def test_existing_record_is_kept(tmp_path):
    (tmp_path / loader_utils.FP8_SOURCE_FILE).write_text(
        '{"model_name": "org/first", "revision": null}'
    )
    loader_utils._record_fp8_source(str(tmp_path), "org/second", None)
    assert (
        json.loads((tmp_path / loader_utils.FP8_SOURCE_FILE).read_text())["model_name"]
        == "org/first"
    )
