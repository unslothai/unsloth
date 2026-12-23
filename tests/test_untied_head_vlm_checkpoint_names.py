# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A tied vision-class model whose lm_head (or embedding) was trained apart: the merged checkpoint spells the vocabulary
tables differently from the live modules, and must still get both."""

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from unsloth.save import _untie_merged_checkpoint  # noqa: E402

LIVE = "model.language_model.embed_tokens.weight"
LAYOUTS = {
    "gemma3_ministral3": (
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
    ),
    "qwen2_5_vl": ("model.embed_tokens.weight", "lm_head.weight"),
    "same_names": (LIVE, "lm_head.weight"),
}


def _write(folder, embed_key, embed, sharded):
    tables = {
        embed_key: embed,
        "model.language_model.embed_tokens_per_layer.weight": torch.zeros(8, 2),
    }
    (folder / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True, "text_config": {"tie_word_embeddings": True}})
    )
    if not sharded:
        save_file(tables, folder / "model.safetensors", metadata = {"format": "pt"})
        return
    names = dict(
        zip(tables, ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"))
    )
    for key, name in names.items():
        save_file({key: tables[key]}, folder / name, metadata = {"format": "pt"})
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": names})
    )


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_both_tables_reach_the_checkpoint(tmp_path, layout, sharded):
    embed_key, head_key = LAYOUTS[layout]
    embed, head = torch.randn(8, 4), torch.randn(8, 4)
    # The tied merge kept only one table (here the head, as modules_to_save = ["lm_head"] leaves it).
    _write(tmp_path, embed_key, head.clone() if sharded else embed, sharded)
    _untie_merged_checkpoint(str(tmp_path), "lm_head.weight", head, embed = (LIVE, embed))
    saved = {}
    for file in tmp_path.glob("*.safetensors"):
        saved.update(load_file(file))
    assert torch.equal(saved[embed_key], embed) and torch.equal(saved[head_key], head)
    config = json.loads((tmp_path / "config.json").read_text())
    assert (
        config["tie_word_embeddings"] is False
        and config["text_config"]["tie_word_embeddings"] is False
    )
    if sharded:
        weight_map = json.loads((tmp_path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        assert weight_map[head_key] == weight_map[embed_key]


def test_an_unknown_layout_stays_tied(tmp_path):
    _write(tmp_path, "decoder.wte.weight", torch.randn(8, 4), False)
    _untie_merged_checkpoint(
        str(tmp_path), "lm_head.weight", torch.randn(8, 4), embed = (LIVE, torch.randn(8, 4))
    )
    assert json.loads((tmp_path / "config.json").read_text())["tie_word_embeddings"] is True
