# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import save


@pytest.mark.parametrize(
    "files, named",
    [
        (["m.Q8_0.gguf", "m.Q4_K_M.gguf"], "m.Q8_0.gguf"),
        (["m.BF16-00001-of-00002.gguf", "m.BF16-00002-of-00002.gguf"], "m.BF16-*-of-00002.gguf"),
    ],
)
def test_the_vision_modelfile_names_one_model_and_its_mmproj(tmp_path, monkeypatch, files, named):
    # `FROM .` takes every GGUF in the folder, and Ollama refuses to mix quantizations.
    folder = tmp_path / "out_gguf"
    folder.mkdir()
    made = [str(folder / name) for name in [*files, "mmproj-m.F16.gguf"]]
    for name, value in {
        "_is_vlm": lambda model: True,
        "_stream_merged_gguf_export": lambda *args, **kwargs: None,
        "_preflight_gguf_disk": lambda **kwargs: (kwargs["save_directory"], True),
        "fix_tokenizer_bos_token": lambda tokenizer: (False, None),
        "_resolve_imatrix_file": lambda *args, **kwargs: None,
        "unsloth_generic_save": lambda **kwargs: None,
        "save_to_gguf": lambda **kwargs: (made, False, True),
    }.items():
        monkeypatch.setattr(save, name, value)
    model = torch.nn.Linear(1, 1)
    model.save_pretrained = lambda *args, **kwargs: None
    model.config = SimpleNamespace(
        _name_or_path = "m", model_type = "m", architectures = ["M"], dtype = torch.float16, to_dict = dict
    )
    tokenizer = SimpleNamespace(
        _ollama_modelfile = "FROM {__FILE_LOCATION__}\n", save_pretrained = lambda *args: None
    )

    result = save.unsloth_save_pretrained_gguf(model, str(tmp_path / "out"), tokenizer = tokenizer)

    with open(result["modelfile_location"], encoding = "utf-8") as file:
        lines = [line for line in file.read().splitlines() if line.startswith("FROM")]
    assert lines == [f"FROM {named}", "FROM mmproj-m.F16.gguf"]
