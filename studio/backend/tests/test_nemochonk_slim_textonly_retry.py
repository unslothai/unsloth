# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A confirmed projector startup failure retries NemoChonk text-only with the vision attempt's env. When that env
carries the slim MTP drafter's LLAMA_SHARE_COMPUTE_BUFFERS=1, the retry argv must keep --spec-draft-n-ubatch 256,
and the drafter-less relaunch after that retry must drop it with the drafter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    # One worker plans the shared launches once.
    pytest.mark.xdist_group("nemochonk_slim_textonly_retry"),
]

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as h  # noqa: E402

MODEL = "nemochonk_95b_a7b_q4kxl"


def _capture(root: Path, mode: str) -> None:
    from core.inference.llama_cpp import LlamaCppBackend

    os.environ["LAUNCH_PLAN_TEXTONLY_RETRY"] = mode
    LlamaCppBackend._find_free_port = staticmethod(lambda: 18443)
    # The simulated RTX 5090 must not inherit the runner's ROCm torch build.
    LlamaCppBackend._torch_is_rocm = staticmethod(lambda _torch: False)
    models = root / "models"
    h.materialize(str(models))
    slim = {**h.PROFILES["r142"], "hip_auto_lib": True}
    h.PROFILES["slim"] = slim
    h.PROFILES["slim_off"] = {**slim, "env": {"UNSLOTH_NEMOCHONK_MTP_SLIM": "0"}}
    cells = [
        dict(id = p, group = "cuda-linux", model = MODEL, vram_gb = 32, ram_gb = 128, gen = 4, profile = p)
        for p in ("slim", "slim_off")
    ]
    (root / "w").mkdir()
    rows = h.run_group("cuda-linux", cells, str(models), str(root / "w"), jobs = 1)
    (root / "plans.json").write_text(json.dumps(rows), encoding = "utf-8")


if __name__ == "__main__":
    _capture(Path(sys.argv[1]), sys.argv[2])


def _rows(tmp_path_factory, mode: str, key: str):
    root = tmp_path_factory.mktemp(f"nemo_slim_retry_{mode}")
    subprocess.run([sys.executable, __file__, str(root), mode], check = True, timeout = 300)
    rows = json.loads((root / "plans.json").read_text(encoding = "utf-8"))
    assert all(not r["error"] and r.get(key) for r in rows.values()), rows
    return rows


@pytest.fixture(scope = "module")
def rows(tmp_path_factory):
    return _rows(tmp_path_factory, "1", "retry_argv")


@pytest.fixture(scope = "module")
def nodraft_rows(tmp_path_factory):
    return _rows(tmp_path_factory, "nodraft", "nodraft_argv")


def test_retry_keeps_slim_draft_ubatch_with_shared_buffers(rows):
    row = rows["slim"]
    assert h.flag(row["argv"], "--spec-draft-n-ubatch") == "256"
    r_argv, r_env = row["retry_argv"], row.get("retry_env_added") or {}
    assert "--mmproj" not in r_argv
    assert r_env.get("LLAMA_SHARE_COMPUTE_BUFFERS") == "1"
    assert h.flag(r_argv, "--spec-draft-n-ubatch") == "256"
    assert r_argv.count("--spec-draft-n-ubatch") == 1


def test_retry_without_slim_adds_nothing(rows):
    row = rows["slim_off"]
    r_argv, r_env = row["retry_argv"], row.get("retry_env_added") or {}
    assert "--mmproj" not in r_argv
    assert "LLAMA_SHARE_COMPUTE_BUFFERS" not in r_env
    assert "--spec-draft-n-ubatch" not in r_argv


def test_nodraft_relaunch_drops_slim_draft_ubatch(nodraft_rows):
    row = nodraft_rows["slim"]
    assert h.flag(row["retry_argv"], "--spec-draft-n-ubatch") == "256"
    nd = row["nodraft_argv"]
    assert "--model-draft" not in nd and "--mmproj" not in nd
    assert "--spec-draft-n-ubatch" not in nd
