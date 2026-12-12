# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import random

import pytest
from datasets import Dataset, Features, Image as HFImage, Sequence, Value
from PIL import Image

from utils.datasets import format_and_template_dataset, format_conversion


@pytest.fixture(autouse = True)
def _restore_global_rng():
    state = random.getstate()
    yield
    random.setstate(state)


def _rows(n = 12):
    return Dataset.from_dict(
        {
            "image": [Image.new("RGB", (8, 8), (i % 256, 0, 0)) for i in range(n)],
            "caption": [[f"row{i} caption{j}" for j in range(5)] for i in range(n)],
        },
        features = Features({"image": HFImage(), "caption": Sequence(Value("string"))}),
    )


def _targets(ambient_seed, **kwargs):
    random.seed(ambient_seed)
    info = format_and_template_dataset(
        _rows(),
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        vlm_instruction = "Describe.",
        dataset_name = "org/captions",
        **kwargs,
    )
    assert info["success"], info["errors"]
    return [row["messages"][1]["content"][0]["text"] for row in info["dataset"]]


def test_same_seed_trains_on_the_same_captions_whatever_the_process_rng():
    first = _targets(1)

    assert _targets(2) == first
    assert _targets(3) == first
    assert [t.split()[0] for t in first] == [f"row{i}" for i in range(12)]


@pytest.mark.parametrize("mapping", [None, {"image": "image", "caption": "text"}])
def test_seed_changes_which_captions_become_targets(mapping):
    kwargs = {"custom_format_mapping": mapping}
    assert _targets(1, seed = 3407, **kwargs) != _targets(1, seed = 1234, **kwargs)
    assert _targets(1, seed = 1234, **kwargs) == _targets(2, seed = 1234, **kwargs)


def test_url_rows_pick_the_same_captions_as_embedded_rows(monkeypatch):
    monkeypatch.setattr(format_conversion, "_fetch_row_image", lambda url: Image.new("RGB", (8, 8)))
    # Past one 500-row download batch, so later batches keep dataset positions.
    rows = _rows(501)
    urls = Dataset.from_dict(
        {
            "image": [f"https://example.com/{i}.png" for i in range(len(rows))],
            "caption": rows["caption"],
        }
    )

    def picks(ds, ambient_seed):
        random.seed(ambient_seed)
        out = format_conversion.convert_to_vlm_format(
            ds, instruction = "Describe.", text_column = "caption", seed = 7
        )
        return [row["messages"][1]["content"][0]["text"] for row in out]

    assert picks(urls, 1) == picks(urls, 2) == picks(rows, 3)
