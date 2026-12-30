# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A checkpoint in a subfolder loads with its own config and tokenizer."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

for name in ("unsloth_zoo", "trl"):
    pytest.importorskip(name)

import unsloth  # noqa: E402
from unsloth.models import loader_utils  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
not_mlx = pytest.mark.skipif(
    getattr(unsloth, "_IS_MLX", False), reason = "the MLX loader reads models its own way"
)
OWN, ABOVE = "template 2.0", "template 1.0"
TOKENIZER = ("tokenizer_config.json", "tokenizer.json")


# One worker: a second one runs the costly module fixture again.
pytestmark = pytest.mark.xdist_group("test_subfolder_checkpoint_tokenizer")


@pytest.fixture(scope = "module")
def loads():
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_subfolder_checkpoint_worker.py")],
        env = {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""},
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
    )
    found = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, run.stdout[-3000:] + run.stderr[-6000:]
    return json.loads(found[-1].removeprefix("RESULT "))


@not_mlx
@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize(
    "case, size, template",
    [
        ("both", 16, OWN),
        ("only", 16, OWN),
        ("folder", 16, OWN),
        ("cached", 16, OWN),
        ("not_prefetched", 16, OWN),
        ("lora on both", 16, OWN),
        ("lora on only", 16, OWN),
        ("no_tokenizer", 16, ABOVE),
        ("passed", 16, ABOVE),
        ("folder passed", 16, ABOVE),
        ("root", 8, ABOVE),
    ],
)
def test_the_checkpoint_brings_its_config_and_tokenizer(loads, entry, case, size, template):
    got = loads[entry][case]
    assert got[:2] == [size, template], got
    assert "checkpoint-1" not in got[2] and got[3] == [], got


@not_mlx
def test_an_audio_checkpoint_without_a_processor_uses_the_one_above(loads):
    assert loads["whisper"] == "WhisperProcessor", loads["whisper"]


@pytest.mark.parametrize(
    "own, above, expected",
    [
        ([*TOKENIZER, "processor_config.json"], ["processor_config.json"], "checkpoint-1"),
        (TOKENIZER, ["preprocessor_config.json"], None),
        (TOKENIZER, TOKENIZER, "checkpoint-1"),
        ([], ["preprocessor_config.json"], None),
    ],
)
def test_a_vision_checkpoint_needs_its_processor(tmp_path, own, above, expected):
    (tmp_path / "checkpoint-1").mkdir()
    for name in above:
        (tmp_path / name).write_text("{}")
    for name in own:
        (tmp_path / "checkpoint-1" / name).write_text("{}")
    got = loader_utils._checkpoint_tokenizer_dir(
        str(tmp_path), {"subfolder": "checkpoint-1/"}, None, None, require_processor = True
    )
    assert Path(got) == (tmp_path / expected if expected else tmp_path)


def test_vllm_refuses_a_subfolder():
    loader_utils.refuse_fast_inference_subfolder({"subfolder": None})
    with pytest.raises(NotImplementedError, match = "checkpoint-1"):
        loader_utils.refuse_fast_inference_subfolder({"subfolder": "checkpoint-1"})
