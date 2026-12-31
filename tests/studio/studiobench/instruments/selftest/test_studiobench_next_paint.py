# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Waiting for a frame that never comes ends with an error that says what the page was doing."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.studio.studiobench.scene.actions import paint_floor_ms

FRAMES_JS = Path(__file__).resolve().parents[1] / "frames.js"

HARNESS = """
const [source, draws] = [process.argv[2], process.argv[3] === "draws"];
const realTimeout = setTimeout;
const limits = [];
globalThis.setTimeout = (fn, ms) => {
  if (ms < 1000) return 0;
  const limit = { ms, open: true };
  limits.push(limit);
  if (!draws) realTimeout(() => limit.open && fn(), 0);
  return limit;
};
globalThis.clearTimeout = (limit) => { limit.open = false; };
globalThis.PerformanceObserver = { supportedEntryTypes: [] };
globalThis.document = { visibilityState: "hidden", hasFocus: () => false };
globalThis.window = globalThis;
let frames = 0;
globalThis.requestAnimationFrame = (fn) => { if (draws && frames++ < 20) realTimeout(() => fn(0), 0); };
new Function(require("fs").readFileSync(source, "utf-8"))();
window.__sbNextPaint().then(
  (at) => console.log(JSON.stringify({ painted: typeof at === "number", open: limits.some((l) => l.open) })),
  (error) => console.log(JSON.stringify({ error: error.message, ms: limits[0].ms })),
);
"""


def _paint(tmp_path, mode):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    harness = tmp_path / "harness.cjs"
    harness.write_text(HARNESS, encoding = "utf-8")
    done = subprocess.run(
        [node, str(harness), str(FRAMES_JS), mode], capture_output = True, text = True, timeout = 60
    )
    assert done.stdout, done.stderr or "the wait never ended"
    return json.loads(done.stdout)


def test_a_drawn_frame_ends_the_wait_and_its_limit(tmp_path):
    assert _paint(tmp_path, "draws") == {"painted": True, "open": False}


def test_a_browser_that_stops_drawing_is_reported(tmp_path):
    got = _paint(tmp_path, "still")
    assert "drew no frame" in got["error"] and "visibility hidden" in got["error"]
    # Well inside the 9 minutes of the workflow step, and far above any frame of a slow runner.
    assert 30_000 <= got["ms"] <= 120_000


class _Page:
    def __init__(self, message):
        self.message = message

    def evaluate(self, *_args):
        raise RuntimeError(self.message)


def test_the_paint_floor_passes_the_report_on(tmp_path):
    message = _paint(tmp_path, "still")["error"]
    with pytest.raises(RuntimeError, match = "drew no frame"):
        paint_floor_ms(_Page(message))
    assert paint_floor_ms(_Page("window.__sbNextPaint is not a function")) is None
