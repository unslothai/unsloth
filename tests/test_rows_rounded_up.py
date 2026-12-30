# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""max_seq_length = 100 and pad_to_multiple_of = 128: batches are 128 wide, and the model must read them whole."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_rows_rounded_up_worker.py")
KINDS = ("SFT", "DPO", "KTO", "Reward")
CASES = ["SFT", *(f"{kind}-{multiple}" for kind in KINDS for multiple in ("128", "auto"))]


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


@pytest.mark.parametrize(
    "limit, multiple, allowed",
    [(100, 128, True), (100, "auto", True), (128, 128, False), (100, None, False), (100, 1, False)],
)
def test_only_a_limit_that_is_no_multiple_is_lifted(limit, multiple, allowed):
    torch = pytest.importorskip("torch")
    pytest.importorskip("unsloth_zoo")
    from unsloth.models._rl_scoring_length import allow_rows_rounded_up

    backbone = torch.nn.Module()
    backbone.embed_tokens = torch.nn.Embedding(2, 2)
    backbone.max_seq_length = limit
    model = torch.nn.Module()
    model.model = backbone
    for args, collator in ((multiple, None), (None, multiple)):
        backbone.__dict__.pop("_unsloth_allow_packed_overlength", None)
        allow_rows_rounded_up(
            SimpleNamespace(pad_to_multiple_of = args),
            SimpleNamespace(pad_to_multiple_of = collator),
            model,
            None,
            "a model name",
        )
        assert getattr(backbone, "_unsloth_allow_packed_overlength", False) is allowed
