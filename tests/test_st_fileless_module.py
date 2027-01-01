# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import json
import sys

import pytest
import torch

pytest.importorskip("sentence_transformers")

from sentence_transformers import util  # noqa: E402
from sentence_transformers.models import Normalize  # noqa: E402
from unsloth import FastSentenceTransformer  # noqa: E402


def test_relative_local_normalize_without_a_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "model"
    folder.mkdir()
    entry = dict(idx = 2, name = "2", path = "2_Normalize", type = "sentence_transformers.models.Normalize")
    (folder / "modules.json").write_text(json.dumps([entry]), encoding = "utf-8")

    def no_hub(*args, **kwargs):
        pytest.fail("A local Normalize folder was looked up on the Hub")

    monkeypatch.setattr(sys.modules[util.load_file_path.__module__], "hf_hub_download", no_hub)
    modules, _ = FastSentenceTransformer._load_modules("model", None, None, None, 32, "mean")

    assert isinstance(modules["2"], Normalize)
    features = {"sentence_embedding": torch.tensor([[3.0, 4.0]])}
    result = modules["2"](features)["sentence_embedding"]
    torch.testing.assert_close(result, torch.tensor([[0.6, 0.8]]))
