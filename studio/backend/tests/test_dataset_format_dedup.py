# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The hub preview and the trainer run one dataset-format detector, not drifting copies."""

import sys
from pathlib import Path

from datasets import Dataset

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from hub.utils import dataset_format  # noqa: E402
from utils.datasets import format_detection  # noqa: E402


def test_hub_detectors_are_the_canonical_ones():
    for name in (
        "detect_custom_format_heuristic",
        "detect_multimodal_dataset",
        "detect_vlm_dataset_structure",
    ):
        assert getattr(dataset_format, name) is getattr(format_detection, name)


def test_first_turn_gate_is_uniform(tmp_path):
    dataset = Dataset.from_list(
        [
            {
                "conversations": [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": "<image> what is this"},
                ],
                "image": str(tmp_path / "a.png"),
            }
        ]
    )
    hub_result = dataset_format.detect_vlm_dataset_structure(dataset)
    utils_result = format_detection.detect_vlm_dataset_structure(dataset)
    assert hub_result == utils_result


def test_resolvable_path_beats_metadata_named_column(tmp_path):
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"")
    dataset = Dataset.from_list(
        [
            {
                "image_filename": "photo.png",
                "photo": str(photo),
                "caption": "a cat",
            }
        ]
    )
    hub_result = dataset_format.detect_vlm_dataset_structure(dataset)
    utils_result = format_detection.detect_vlm_dataset_structure(dataset)
    assert hub_result == utils_result
    assert utils_result["image_column"] == "photo"


def test_image_url_detection_uses_path_before_query_and_fragment():
    for value, expected in [
        ("https://example.org/chart.PNG#view", True),
        ("https://example.org/post?next=chart.png", False),
        ("/post?next=chart.png", False),
        ("https://example.org/download?file=chart.png", True),
        ("/download?file=chart.png", True),
        ("https://example.org/download?image=photo.webp#zoom", True),
        ("https://example.org/chart.jpg?size=2", True),
        ("https://www.bing.com/th?id=OHR.Cat_1920x1080.jpg", True),
        ("https://example.org/_next/image?url=%2Fchart.png&w=640&q=75", True),
        ("https://example.org/download?file=chart.png&token=abc", True),
        ("https://example.org/w/index.php?title=File:Cat.jpg&action=edit", False),
        ("https://example.org/w/index.php?title=File:Cat.jpg#filehistory", False),
        ("https://example.org/watch?v=abc How do I save a .png? Thanks", False),
        ("https://example.org/chart.jpg#view notes", False),
        ("/static/chart.png?v=2 is missing", False),
        ("https://example.org/w/index.php?title=Special:Redirect/file/Cat.jpg", True),
        ("https://example.org/view?cat.png", True),
        ("https://example.org/login?a=1&returnUrl=/chart.png", False),
        ("https://example.org/search?q=chart.png", False),
        ("local.png", True),
        ("photo#1.png", True),
        ("/data/set#3/why?.png", True),
        ("/data/image.php?pic=12.jpg", True),
        ("How do I convert .webp to .png?", False),
        ("Is chart.png #1?", False),
        ("s3://bucket/cat.png?versionId=3HL4", False),
        ("http://[your-host]/docs has the setup steps", False),
    ]:
        result = format_detection.detect_multimodal_dataset([{"asset": value}])
        assert result["is_image"] is expected, f"failed for {value!r}"
