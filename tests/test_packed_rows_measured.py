# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/_packed_rows_measured.py: every causal LM class is on it, and the ones it trusts keep rows apart here too."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("unsloth._packed_rows")
from unsloth._packed_rows_measured import NOT_LISTED, ROWS_KEPT_APART  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import measure_packed_rows as script  # noqa: E402

CLASSES = script.causal_lm_classes()


def test_every_class_of_this_transformers_version_was_measured():
    missing = sorted(set(CLASSES) - ROWS_KEPT_APART - set(NOT_LISTED))
    assert not missing, (
        f"transformers {transformers.__version__} has causal LM classes nobody measured for packed rows: {missing}. "
        "Run scripts/measure_packed_rows.py (measure, loaded, write: see its first lines) and commit unsloth/_packed_rows_measured.py."
    )
    assert not ROWS_KEPT_APART & set(NOT_LISTED)


@pytest.mark.parametrize("name", sorted(ROWS_KEPT_APART & set(CLASSES)))
def test_a_listed_class_keeps_documents_apart(name):
    try:
        model = script.tiny_model(name, CLASSES[name], "sdpa")
    except ValueError as error:
        if "does not support an attention implementation" not in str(error):
            raise
        model = script.tiny_model(name, CLASSES[name], "eager")
    moved, control = script.second_document_moves(model)
    assert control > 0 and moved <= 1e-3 * control


def test_gpt_oss_is_not_trusted():
    """Unsloth's own gpt-oss attention sees no document borders, the one of Transformers does."""
    assert "GptOssForCausalLM" not in ROWS_KEPT_APART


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
