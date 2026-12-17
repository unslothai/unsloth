# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth/Inkling-2-Mini-GGUF publishes its mainline-layout DSpark drafter under the root name and the original one as
dspark-Inkling-2-Mini-Q8_0_Old.gguf: Studio picks the root file, UNSLOTH_INKLING_DSPARK_MAINLINE=0 picks _Old."""

from __future__ import annotations

import importlib

import pytest

from core.inference.llama_cpp import _pick_dspark
from utils.models.drafters.common import _drafter_pairing_stem
from utils.models.model_config import detect_dspark_file, dspark_preference_key

ROOT = "dspark-Inkling-2-Mini-Q8_0.gguf"
OLD = "dspark-Inkling-2-Mini-Q8_0_Old.gguf"
LISTING = [
    "Inkling-2-Mini-UD-Q4_K_XL.gguf",
    ROOT,
    OLD,
    "dspark/dspark-Inkling-2-Mini-BF16.gguf",
    "mmproj-F16.gguf",
]


@pytest.fixture
def old_first(monkeypatch):
    from utils.models.drafters import preference
    monkeypatch.setattr(preference, "_INKLING_DSPARK_MAINLINE", False)


@pytest.fixture
def mainline_first(monkeypatch):
    from utils.models.drafters import preference
    monkeypatch.setattr(preference, "_INKLING_DSPARK_MAINLINE", True)


def test_the_listing_pick_prefers_the_mainline_inkling2_mini_drafter(mainline_first):
    assert _pick_dspark(LISTING) == ROOT
    assert _pick_dspark(list(reversed(LISTING))) == ROOT
    assert dspark_preference_key(ROOT) < dspark_preference_key(OLD)


def test_the_kill_switch_prefers_the_old_inkling2_mini_drafter(old_first):
    assert _pick_dspark(LISTING) == OLD
    assert _pick_dspark(list(reversed(LISTING))) == OLD
    assert dspark_preference_key(OLD) < dspark_preference_key(ROOT)


@pytest.mark.parametrize(
    "value, expected",
    [(None, True), ("", True), ("1", True), ("true", True), ("0", False), (" 0 ", False)],
)
def test_the_switch_reads_only_zero_as_off(monkeypatch, value, expected):
    from utils.models.drafters import preference
    if value is None:
        monkeypatch.delenv("UNSLOTH_INKLING_DSPARK_MAINLINE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_INKLING_DSPARK_MAINLINE", value)
    try:
        assert importlib.reload(preference)._INKLING_DSPARK_MAINLINE is expected
    finally:
        monkeypatch.delenv("UNSLOTH_INKLING_DSPARK_MAINLINE", raising = False)
        importlib.reload(preference)


@pytest.mark.parametrize("fixture", ["mainline_first", "old_first"])
def test_with_one_copy_the_pick_is_unchanged(request, fixture):
    request.getfixturevalue(fixture)
    assert _pick_dspark([ROOT, "dspark/dspark-Inkling-2-Mini-BF16.gguf"]) == ROOT
    assert _pick_dspark([OLD]) == OLD


@pytest.mark.parametrize("fixture", ["mainline_first", "old_first"])
def test_other_models_rank_as_before(request, fixture):
    request.getfixturevalue(fixture)
    names = ["dspark-Foo-BF16.gguf", "dspark-Foo-Q8_0.gguf", "dspark-Foo-Q8_0_Old.gguf"]
    # Only the Inkling-2-Mini file names are ranked; any other _Old file sorts by precision and name as before.
    assert _pick_dspark(names) == "dspark-Foo-Q8_0.gguf"


def test_the_old_name_pairs_with_the_inkling2_mini_family():
    assert _drafter_pairing_stem(OLD, kind = "dspark") == _drafter_pairing_stem(ROOT, kind = "dspark")
    assert _drafter_pairing_stem(OLD, kind = "dspark") == "inkling-2-mini"


@pytest.mark.parametrize("fixture, expected", [("mainline_first", ROOT), ("old_first", OLD)])
def test_a_local_folder_with_both_drafters(request, tmp_path, fixture, expected):
    request.getfixturevalue(fixture)
    weight = tmp_path / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    weight.write_bytes(b"GGUF" + b"\0" * 60)
    for name in (ROOT, OLD):
        (tmp_path / name).write_bytes(b"GGUF" + b"\0" * 60)
    assert detect_dspark_file(str(weight)) == str(tmp_path / expected)


@pytest.mark.parametrize("fixture", ["mainline_first", "old_first"])
@pytest.mark.parametrize("only", [ROOT, OLD])
def test_a_local_folder_with_one_drafter_still_finds_it(request, tmp_path, fixture, only):
    request.getfixturevalue(fixture)
    weight = tmp_path / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    weight.write_bytes(b"GGUF" + b"\0" * 60)
    (tmp_path / only).write_bytes(b"GGUF" + b"\0" * 60)
    assert detect_dspark_file(str(weight)) == str(tmp_path / only)
