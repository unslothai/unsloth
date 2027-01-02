# SPDX-License-Identifier: AGPL-3.0-only
"""The dashboard and the meter must integrate the same measured intervals."""

import json
from pathlib import Path

import pytest

from test_energy_math import J, T, new_book, point, tick, today


CASES = json.loads(
    (Path(__file__).parent / "fixtures/energy_windows.json").read_text(encoding = "utf-8")
)


@pytest.mark.parametrize("case", CASES, ids = [row["name"] for row in CASES])
def test_shared_sensor_window(case):
    book = new_book()
    before = None
    for t in case["polls"]:
        samples = [(at, w) for at, w in case["package"] if at <= t]
        stamp, cpu = samples[-1]
        if t == case.get("missingPackageAt"):
            stamp = cpu = None
            samples = []
        gpu = case["gpuWatts"]
        current = point(
            t,
            stamp,
            cpu,
            None if t == case["missingDrawAt"] else gpu,
            cpuTrace = [(T + at, w) for at, w in samples if w is not None],
            gpuStamp = T + t,
            gpuSet = "single",
            gpuTrace = [(T + at, gpu) for at in range(max(t - 8000, 0), t + 1, 100)],
        )
        if before is not None:
            tick(book, before, current)
        before = current
    assert today(book)["cpu"] * J == pytest.approx(case["cpuJ"])
    assert today(book)["gpu"] * J == pytest.approx(case["gpuJ"])
