# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import re
import types
from pathlib import Path

import pytest

from tests._cp_tp_rl_runs import FOUR_CARD_RUNS_IN_CI, four_card_runs
from tests.conftest import skip_on_request_runs

_ROOT = Path(__file__).resolve().parents[1]
_CI = _ROOT / ".github" / "workflows" / "core-repo-tests-ci.yml"


class _Item:
    def __init__(self, param):
        self.id, self.marks = param.id, list(param.marks)

    def get_closest_marker(self, name):
        return next((m for m in self.marks if m.name == name), None)

    def add_marker(self, mark):
        self.marks.append(mark)


def _run_by(expression):
    files = (_ROOT / "tests").glob("test_moe_four_cards_*_gloo.py")
    archs = [
        re.search(r'four_card_runs\("(.+)"\)', f.read_text(encoding = "utf-8"))[1] for f in files
    ]
    items = [_Item(param) for arch in archs for param in four_card_runs(arch).args[1]]
    config = types.SimpleNamespace(getoption = lambda name: expression)
    skip_on_request_runs(config, items)
    return len(items), sorted(i.id for i in items if not i.get_closest_marker("skip"))


def test_ci_does_the_listed_four_card_runs_and_no_others():
    expressions = set(re.findall(r"-m '([^']+)'", _CI.read_text(encoding = "utf-8")))
    assert expressions
    for expression in expressions:
        assert _run_by(expression)[1] == sorted("-".join(run) for run in FOUR_CARD_RUNS_IN_CI)


@pytest.mark.parametrize("expression", ["slow or not slow", "gpu or slow", "on_request"])
def test_every_run_can_be_asked_for(expression):
    found, run = _run_by(expression)
    assert found == len(run) > len(FOUR_CARD_RUNS_IN_CI)
