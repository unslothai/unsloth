// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioSourceStatus } from "../src/features/audio/hooks/audio-source-state.ts";
import { audioPage, model } from "./helpers/audio-page.ts";

const clip = (id: string) => ({ kind: "clip", id, name: id, durationS: 9 });
const deleted: AudioSourceStatus = {
  phase: "error",
  message: "This clip was deleted. Pick another one.",
  gone: true,
};

const TOOLS = [
  ["clone", "CloneBox", "clone", "setReferenceStatus", "stores/audio-clone-store.ts", "useAudioCloneStore", "reference"],
  ["edit", "EditBox", "edit", "setSourceStatus", "stores/audio-edit-store.ts", "useAudioEditStore", "source"],
  ["separate", "SeparateBox", "separate", "setSourceStatus", "stores/audio-separate-store.ts", "useAudioSeparateStore", "source"],
  ["clean", "SeparateBox", "separate", "setSourceStatus", "stores/audio-separate-store.ts", "useAudioSeparateStore", "source"],
] as const;

for (const [tool, box, prop, report, file, store, field] of TOOLS) {
  test(`${tool}: a picked clip that was deleted can be replaced from the library`, async () => {
    const page = await audioPage();
    await page.tool(tool);
    const state = page.audio(file)[store];
    const ways = () => [
      page.find("AddButton").at(-1)!.props.label,
      page.find("PickSound").length,
    ];
    const say = (status: AudioSourceStatus) =>
      page.act(() => page.find(box)[0].props[prop][report](status));
    assert.deepEqual(ways(), ["Add a file", 1]);
    await page.act(() => state.setState({ [field]: clip("a") }));
    await say({ phase: "ready" });
    assert.deepEqual(ways(), ["Use another file", 0]);
    await say(deleted);
    assert.deepEqual(ways(), ["Add a file", 1]);
    await say({ phase: "expired" });
    assert.deepEqual(ways(), ["Add a file", 1]);
  });
}

test("convert: the buttons serve the sound that is missing", async () => {
  const page = await audioPage();
  await page.tool("convert");
  const { useAudioConvertStore } = page.audio("stores/audio-convert-store.ts");
  const ways = () => {
    const [pick] = page.find("PickSound");
    return pick ? (pick.props.voices ? "target" : "source") : "none";
  };
  const say = (which: "setSourceStatus" | "setTargetStatus", status: AudioSourceStatus) =>
    page.act(() => page.find("ConvertBox")[0].props.convert[which](status));
  assert.equal(ways(), "source");
  await page.act(() => useAudioConvertStore.setState({ source: clip("a") }));
  assert.equal(ways(), "target");
  await say("setSourceStatus", deleted);
  assert.equal(ways(), "source");
  const record = () => page.find("RecordButton").at(-1)?.props;
  let stopped = 0;
  page.find("ConvertBox")[0].props.convert.sourceHandle.current = { stop: () => void stopped++ };
  await say("setSourceStatus", { phase: "recording", startedAt: 1 });
  record()?.onStop();
  assert.equal(stopped, 1, "Stop must reach the recording that replaces the lost source");
  await say("setSourceStatus", { phase: "ready" });
  await page.act(() => useAudioConvertStore.setState({ target: clip("b") }));
  assert.equal(ways(), "none");
  await say("setTargetStatus", deleted);
  assert.equal(ways(), "target");
});

test("Transcribe does not run a clip that was deleted, but runs the old one after a refused file", async () => {
  const page = await audioPage();
  page.world.listening.here.add(model("Qwen3-ASR-0.6B"));
  page.heard.setState({ source: clip("a") });
  await page.tool("transcribe");
  const props = () => page.find("TranscribePage")[0].props;
  const say = (status: AudioSourceStatus) => page.act(() => props().onSourceStatusChange(status));
  await say({ phase: "ready" });
  await say({ phase: "error", message: "This file is empty." });
  assert.equal(props().blocker, null);
  await say(deleted);
  assert.equal(props().blocker?.reason, deleted.message);
});
