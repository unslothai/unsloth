# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/_packed_rows_measured.py: every causal LM class is on it, and the ones it trusts keep rows apart here too."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("unsloth._packed_rows")
from unsloth._packed_rows_measured import NOT_LISTED, ROWS_KEPT_APART  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_packed_rows.py"
sys.path.insert(0, str(SCRIPT.parent))
import measure_packed_rows as script  # noqa: E402

CLASSES = script.causal_lm_classes()
LISTED = sorted(ROWS_KEPT_APART & set(CLASSES))
PATCHED = "GptOssForCausalLM"


def test_every_class_of_this_transformers_version_was_measured():
    missing = sorted(set(CLASSES) - ROWS_KEPT_APART - set(NOT_LISTED))
    assert not missing, (
        f"transformers {transformers.__version__} has causal LM classes nobody measured for packed rows: {missing}. "
        "Run scripts/measure_packed_rows.py (measure, loaded, write: see its first lines) and commit unsloth/_packed_rows_measured.py."
    )
    assert not ROWS_KEPT_APART & set(NOT_LISTED)


@pytest.fixture(scope = "module")
def answers(tmp_path_factory):
    """Every listed class as Unsloth's loader hands it out for a GPU, in processes of their own: its patches stay."""
    names, count = [*LISTED, PATCHED], 3
    # Import this checkout, whatever else is installed.
    path = os.pathsep.join([str(SCRIPT.parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])])
    runs = []
    for i in range(count):
        cache = str(tmp_path_factory.mktemp("compiled"))
        env = {**os.environ, "PYTHONPATH": path, "UNSLOTH_COMPILE_LOCATION": cache}
        command = [sys.executable, str(SCRIPT), "loaded", "-", "--only", *names[i::count]]
        log = open(tmp_path_factory.mktemp("log") / "log.txt", "w+", encoding = "utf-8")
        runs.append((subprocess.Popen(command, env = env, stdout = log, stderr = log), log))
    out = {}
    try:
        for run, log in runs:
            code = run.wait(timeout = 900)
            log.seek(0)
            lines = log.read().splitlines()
            assert code == 0, "\n".join(lines[-30:])
            told = (x.split(": ", 1) for x in lines if ": " in x)
            out.update(x for x in told if x[0].removesuffix(" attention") in names)
    finally:
        for run, log in runs:
            run.kill()
            log.close()
    return out


@pytest.mark.parametrize("name", LISTED)
def test_a_listed_class_keeps_documents_apart_as_unsloth_loads_it(name, answers):
    assert answers[name] == "clean"


def test_the_measured_classes_are_the_ones_unsloth_changed(answers):
    """Else the test above only sees what Transformers ships. Unsloth has an attention of its own for gpt-oss, and
    rows with position_ids alone, as the list promises them, mix there."""
    assert answers[f"{PATCHED} attention"].startswith("unsloth")
    assert PATCHED not in ROWS_KEPT_APART


def test_the_writer_never_lists_a_class_that_failed_on_one_version(tmp_path):
    import json

    target = tmp_path / "measured.py"
    clean = {"sdpa": "clean", "eager": "clean", "loaded": "clean"}
    eager = {
        **clean,
        "sdpa": "no tiny copy: X does not support an attention implementation through",
    }
    leaks = {**clean, "eager": "check: mixes, moves 1 of 1"}
    patched = {**clean, "loaded": "loaded by Unsloth: mixes, moves 1 of 1"}
    unloaded = {"sdpa": "clean", "eager": "clean"}
    old = {"A": clean, "B": leaks, "C": clean, "D": eager, "F": patched, "G": unloaded}
    new = {"A": clean, "B": clean, "C": leaks, "E": clean, "F": clean, "G": clean}
    old, new = ({"transformers": v, "classes": c} for v, c in (("1", old), ("2", new)))
    for data in (old, new):
        path = tmp_path / f"{data['transformers']}.json"
        path.write_text(json.dumps(data), encoding = "utf-8")
        script.write([path], target)
    listed = {}
    exec(target.read_text(encoding = "utf-8"), listed)
    assert listed["ROWS_KEPT_APART"] == {"A", "D", "E"}
    assert set(listed["NOT_LISTED"]) == {"B", "C", "F", "G"}
    assert listed["NOT_LISTED"]["F"] == patched["loaded"]
    assert listed["NOT_LISTED"]["G"] == "not measured as Unsloth loads it"
    assert listed["MEASURED_WITH"] == ["1", "2"]
