// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  isVoiceRequested,
  registerVoiceThreadReset,
  registerVoiceToggle,
  requestVoiceEnd,
  requestVoiceThreadReset,
  requestVoiceToggle,
  setLoopMode,
  subscribeVoiceRequested,
  voiceOffEpoch,
  voiceRunToStop,
} from "../src/features/chat/voice/voice-loop-bridge.ts";

const SRC = new URL("../src/", import.meta.url);
const read = (relative: string) => readFileSync(new URL(relative, SRC), "utf8");

// Runs first: the requested flag is module state that only ever turns on.
test("the loop is not requested until Voice is clicked, then stays requested", () => {
  assert.equal(isVoiceRequested(), false);
  let notified = 0;
  const unsubscribe = subscribeVoiceRequested(() => notified++);
  requestVoiceToggle();
  requestVoiceToggle();
  assert.equal(isVoiceRequested(), true);
  assert.equal(notified, 1);
  unsubscribe();
  registerVoiceToggle(() => {});
  registerVoiceToggle(null);
});

test("clicks before the loop registers replay by parity", () => {
  for (const clicks of [1, 2, 3, 4]) {
    let toggled = 0;
    for (let i = 0; i < clicks; i++) requestVoiceToggle();
    registerVoiceToggle(() => toggled++);
    assert.equal(toggled, clicks % 2, `${clicks} early clicks`);
    registerVoiceToggle(null);
  }
});

test("a click with the loop registered toggles at once and is not replayed later", () => {
  let toggled = 0;
  registerVoiceToggle(() => toggled++);
  requestVoiceToggle();
  assert.equal(toggled, 1);
  registerVoiceToggle(null);
  registerVoiceToggle(() => toggled++);
  assert.equal(toggled, 1);
  registerVoiceToggle(null);
});

test("each switch to off starts a new epoch, so a recording that crossed it stays dropped", () => {
  setLoopMode("active");
  const before = voiceOffEpoch();
  setLoopMode("off");
  assert.equal(voiceOffEpoch(), before + 1);
  setLoopMode("off");
  setLoopMode("configuring");
  assert.equal(voiceOffEpoch(), before + 1);
});

test("the voice chunk is rendered only once Voice is requested", () => {
  const thread = read("components/assistant-ui/thread.tsx");
  for (const name of ["VoiceOrb", "VoiceEngine", "VoiceMuteButton", "VoiceControlButton"]) {
    const at = thread.indexOf(`<${name} />`);
    assert.ok(at > 0, name);
    const gate = thread.lastIndexOf("{voiceRequested && ", at);
    assert.ok(gate > 0 && at - gate < 160, `${name} is gated on voiceRequested`);
  }
  // The overlay mounts only in the pane with the composer, never in each Compare pane.
  const orb = thread.indexOf("<VoiceOrb />");
  assert.ok(orb - thread.lastIndexOf("{voiceRequested && !hideComposer && (", orb) < 160);
});

test("the loop's mic plays nothing back and starts its context", () => {
  const adapter = read("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.doesNotMatch(adapter, /processor\.connect\(audioCtx\.destination\)/);
  assert.match(adapter, /sink\.gain\.value = 0;/);
  assert.match(adapter, /processor\.connect\(sink\);\s*sink\.connect\(audioCtx\.destination\);/);
  assert.ok(
    adapter.indexOf("await audioCtx.resume();") < adapter.indexOf("createScriptProcessor("),
  );
});

test("a thread switch stops only the run the loop was voicing, and only while it runs", () => {
  assert.equal(voiceRunToStop("a", "a", { a: true }), "a");
  assert.equal(voiceRunToStop("a", "a", { a: false }), null);
  assert.equal(voiceRunToStop("a", "b", { a: true }), null);
  assert.equal(voiceRunToStop(null, null, {}), null);
  assert.equal(voiceRunToStop("a", null, { a: true }), null);
});

test("the thread reset hands the loop the thread it is leaving", () => {
  const seen: Array<string | null> = [];
  registerVoiceThreadReset((prev) => seen.push(prev));
  requestVoiceThreadReset("old");
  requestVoiceThreadReset(null);
  registerVoiceThreadReset(null);
  requestVoiceThreadReset("ignored");
  assert.deepEqual(seen, ["old", null]);
});

test("the orb's End control turns voice off through the toggle and never turns it on", () => {
  let toggled = 0;
  registerVoiceToggle(() => toggled++);
  setLoopMode("off");
  requestVoiceEnd();
  assert.equal(toggled, 0);
  setLoopMode("active");
  requestVoiceEnd();
  assert.equal(toggled, 1);
  setLoopMode("off");
  registerVoiceToggle(null);
  const orb = read("components/assistant-ui/voice-orb.tsx");
  assert.match(orb, /onClick=\{\(\) => requestVoiceEnd\(\)\}/);
  assert.match(orb, /\{showOverlay && <VoiceEndButton \/>\}/);
  assert.match(orb, /t\("voiceControls\.end"\)/);
});
