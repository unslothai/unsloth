# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

DIO = "LLAMA_MOE_CACHE_DIRECT_IO"
CELL = "cuda-linux|inkling2_mini_q4kxl|v08|g4|r24|"


def _cell(cid: str) -> dict:
    group, model, vram, gen, ram, profile = cid.split("|")
    return dict(
        id = cid,
        group = group,
        model = model,
        vram_gb = int(vram[1:]),
        gen = int(gen[1:]),
        ram_gb = int(ram[1:]),
        profile = profile,
    )


def _run(
    tmp_path: Path,
    cids,
    extra_env,
    retry = False,
) -> dict:
    models_dir = tmp_path / "models"
    if not models_dir.exists():
        H.materialize(str(models_dir))
    by_group: dict = {}
    for cid in cids:
        by_group.setdefault(cid.split("|")[0], []).append(_cell(cid))
    out = {}
    for group, cells in by_group.items():
        cdir = tmp_path / f"run_{group}_{len(list(tmp_path.iterdir()))}"
        cdir.mkdir(parents = True)
        spec = cdir / "cells.json"
        spec.write_text(json.dumps(cells), encoding = "utf-8")
        env = dict(os.environ)
        env["LAUNCH_PLAN_ENV"] = json.dumps(extra_env)
        env.pop("LAUNCH_PLAN_TEXTONLY_RETRY", None)
        if retry:
            env["LAUNCH_PLAN_TEXTONLY_RETRY"] = "1"
        cmd = [
            sys.executable,
            str(_TESTS_DIR / "_launch_plan_harness.py"),
            "--group",
            group,
            "--cells",
            str(spec),
            "--models",
            str(models_dir),
            "--workdir",
            str(cdir),
            "-j",
            "1",
        ]
        res = subprocess.run(cmd, capture_output = True, text = True, env = env, timeout = 900)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        loaded = json.loads((cdir / "results.json").read_text(encoding = "utf-8"))
        for cid, row in loaded.items():
            for key in ("env_added", "retry_env_added"):
                row[key] = {
                    k: str(v).replace(str(cdir), "<RUN>") for k, v in (row.get(key) or {}).items()
                }
            out[cid] = (
                row,
                H.summary(row, str(models_dir)),
                H.normalize(row["argv"], str(models_dir)),
            )
    return out


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_inkling_8gb_21gib_turns_the_reader_off(tmp_path):
    names = ("ink_once", "ink_once_off", "ink_once_user", "ink_once_18g")
    res = _run(tmp_path, [CELL + p for p in names], {})
    row, summ, argv = res[CELL + "ink_once"]
    assert H.flag(argv, "--moe-cache-mib") == "auto" and H.flag(argv, "--cache-ram"), summ
    assert row["env_added"].get(DIO) == "0", summ
    # Kill switch, a user choice and an 18 GiB host keep llama.cpp's choice.
    assert DIO not in res[CELL + "ink_once_off"][0]["env_added"], res[CELL + "ink_once_off"][1]
    assert res[CELL + "ink_once_user"][0]["env_added"].get(DIO) != "0", res[CELL + "ink_once_user"][
        1
    ]
    assert DIO not in res[CELL + "ink_once_18g"][0]["env_added"], res[CELL + "ink_once_18g"][1]
    # Only the env changes: argv is identical with the switch off.
    assert argv == res[CELL + "ink_once_off"][2]
