// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  bargeOnset,
  createBargeGate,
  stepBargeGate,
} from "../src/features/chat/voice/barge-gate.ts";

const FRAME_MS = 85;

function feed(
  gate: ReturnType<typeof createBargeGate>,
  rms: number,
  frames: number,
) {
  let fired = false;
  for (let i = 0; i < frames; i++)
    fired = stepBargeGate(gate, rms, FRAME_MS) || fired;
  return fired;
}

test("the reply leaking into the mic never cuts it off", () => {
  const gate = createBargeGate();
  assert.equal(feed(gate, 0.03, 200), false);
});

test("a held burst cuts in, a short one does not", () => {
  const short = createBargeGate();
  feed(short, 0.005, 20);
  assert.equal(feed(short, 0.2, 5), false);
  const held = createBargeGate();
  feed(held, 0.005, 20);
  assert.equal(feed(held, 0.2, 6), true);
});

test("a loud leak raises the bar above the fixed minimum", () => {
  const gate = createBargeGate();
  feed(gate, 0.04, 100);
  assert.equal(feed(gate, 0.07, 10), false);
  assert.equal(feed(gate, 0.2, 6), true);
});

test("a cough-length burst does not cut in", () => {
  const gate = createBargeGate();
  feed(gate, 0.005, 20);
  assert.equal(feed(gate, 0.3, 4), false);
  assert.equal(feed(gate, 0.005, 5), false);
});

test("a shorter hold applies when a detector confirms the burst afterwards", () => {
  const gate = createBargeGate(250);
  let fired = false;
  for (let i = 0; i < 3; i++) fired = stepBargeGate(gate, 0.2, 93);
  assert.equal(fired, true);
});

test("a barge-in keeps the words before the gate fired", () => {
  const rms = [
    0, 0, 0, 0.034, 0.113, 0.072, 0.013, 0.027, 0.063, 0.057, 0.03, 0.003,
    0.001, 0, 0.07, 0.095, 0.079,
  ];
  const gate = createBargeGate(250);
  const loud: boolean[] = [];
  let firedAt = -1;
  rms.forEach((r, i) => {
    const fired = stepBargeGate(gate, r, FRAME_MS);
    loud.push(gate.wasLoud);
    if (fired && firedAt < 0) firedAt = i;
  });
  assert.equal(firedAt, 8);
  assert.ok(bargeOnset(loud.slice(0, firedAt + 1), 5, 8) <= loud.indexOf(true));
});

test("the lookback never reaches past a long pause, and keeps the usual preroll at least", () => {
  const loud = [
    true,
    true,
    false,
    false,
    false,
    false,
    false,
    false,
    true,
    true,
    true,
  ];
  assert.equal(bargeOnset(loud, 5, 3), 7);
  assert.equal(bargeOnset([false, false, false, false], 2, 2), 2);
  assert.equal(bargeOnset([true, true], 2, 8), 0);
});

test("speech with an inter-word dip every third frame cuts in", () => {
  for (const hold of [250, 450]) {
    const gate = createBargeGate(hold);
    feed(gate, 0.005, 20);
    let fired = false;
    for (let i = 0; i < 12 && !fired; i++) {
      fired = stepBargeGate(gate, i % 3 === 2 ? 0.01 : 0.2, FRAME_MS);
    }
    assert.equal(fired, true, `hold ${hold}`);
  }
});

test("sparse echo spikes with quiet between them never add up to a cut", () => {
  const gate = createBargeGate(250);
  feed(gate, 0.005, 20);
  let fired = false;
  for (let i = 0; i < 60; i++) fired = stepBargeGate(gate, i % 3 === 0 ? 0.2 : 0.005, FRAME_MS) || fired;
  assert.equal(fired, false);
});

test("a gap longer than a word break starts the run over", () => {
  const gate = createBargeGate(450);
  feed(gate, 0.005, 20);
  assert.equal(feed(gate, 0.2, 4), false);
  assert.equal(feed(gate, 0.005, 5), false);
  assert.equal(feed(gate, 0.2, 2), false);
});

test("speech held just under the bar does not lift the echo floor", () => {
  const gate = createBargeGate(450);
  // A floor whose 2x bar (BARGE_OVER_BLEED) clears the fixed 0.045, so the ceiling is what guards it.
  feed(gate, 0.03, 40);
  const bar = gate.bleed * 2;
  assert.ok(bar > 0.045);
  assert.equal(feed(gate, bar * 0.92, 60), false);
  assert.ok(gate.bleed < 0.033, `floor ran to ${gate.bleed}`);
  assert.equal(feed(gate, bar * 1.15, 6), true);
});
