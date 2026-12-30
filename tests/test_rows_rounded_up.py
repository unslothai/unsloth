# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_rows_rounded_up_worker.py")
KINDS = ("SFT", "DPO", "KTO", "Reward")
CASES = ["SFT", *(f"{kind}-{multiple}" for kind in KINDS for multiple in ("128", "auto"))]


# One worker: a second one runs the costly module fixture again.
pytestmark = pytest.mark.xdist_group("test_rows_rounded_up")


@pytest.fixture(scope = "module")
def widths(tmp_path_factory):
    for name in ("torch", "trl", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} not installed")
    env = dict(os.environ, HF_HUB_OFFLINE = "1", UNSLOTH_IS_PRESENT = "1")
    env.update(UNSLOTH_COMPILE_LOCATION = str(tmp_path_factory.mktemp("compiled")))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, str(WORKER), *CASES], env = env, capture_output = True, text = True, timeout = 900
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, (done.stdout + done.stderr)[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("case", CASES)
def test_the_model_reads_the_batch_whole(widths, case):
    if case not in widths:
        pytest.skip("this TRL does not have the setting")
    batch, read = widths[case]
    assert read == batch
    assert batch == 128 if "-" in case else batch <= 100


def test_gemma2_reads_columns_past_its_rope_table(widths):
    fits, rounded_up = widths["gemma2"]["tables"]
    assert widths["gemma2"]["same"]
    assert fits == [100, 100]
    assert len(rounded_up) == 2 and min(rounded_up) >= 128


def _backbone(limit):
    torch = pytest.importorskip("torch")
    pytest.importorskip("unsloth_zoo")

    backbone = torch.nn.Module()
    backbone.embed_tokens = torch.nn.Embedding(2, 2)
    backbone.max_seq_length = limit
    model = torch.nn.Module()
    model.model = backbone
    return model, backbone


@pytest.mark.parametrize(
    "limit, multiple, width",
    [
        (100, 128, 128),
        (100, "auto", 128),
        (300, np.int64(128), 384),
        (128, 128, 0),
        (100, None, 0),
        (100, 1, 0),
        (100, "none", 0),
        (100, (64, 128), 0),
        (100, np.array([64, 128]), 0),
    ],
)
def test_only_a_limit_that_is_no_multiple_is_rounded_up(limit, multiple, width):
    model, backbone = _backbone(limit)
    from unsloth.models._rl_scoring_length import allow_rows_rounded_up
    for args, collator in ((multiple, None), (None, multiple)):
        backbone.__dict__.pop("_unsloth_rows_rounded_to", None)
        allow_rows_rounded_up(
            SimpleNamespace(pad_to_multiple_of = args),
            SimpleNamespace(pad_to_multiple_of = collator),
            model,
            None,
            "a model name",
        )
        assert getattr(backbone, "_unsloth_rows_rounded_to", 0) == width


@pytest.mark.parametrize("length, read", [(90, 90), (128, 128), (129, 100), (300, 100)])
def test_longer_rows_are_still_cut(widths, length, read):
    assert widths["cut"][str(length)] == read
