// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { audioPage, model } from "./helpers/audio-page.ts";
import { open, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { handler } from "./helpers/page-code.ts";

registerBundlerResolver();
const { sourceErrorOf } = await import("../src/features/audio/hooks/audio-source-state.ts");

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

test("Speak pressed before the model is open makes the clip, also when it needs the recording's words first", async () => {
  for (const name of ["VoxCPM2", "OmniVoice"]) {
    const page = await audioPage({ here: [model(name)] });
    page.world.listening.here.add(model("Qwen3-ASR-0.6B"));
    await page.go(false);
    await page.go(true);
    await page.settle();
    await page.act(() => page.audio("stores/audio-workspace-store.ts").useAudioWorkspaceStore.getState().requestWorkflow("clone"));
    await page.act(() =>
      page.clones.setState({ reference: { kind: "clip", id: "a", name: "a", durationS: 9 }, referenceText: "", text: "Hello there" }),
    );
    await page.pick(model(name));
    await page.press();
    await page.act(() => page.world.loads.at(-1)!.finish());
    for (let i = 0; i < 5; i += 1) {
      await wait(5);
      await page.settle();
    }
    assert.deepEqual(page.world.made.map(({ tool }: { tool: string }) => tool), ["clone"], name);
  }
});

test("a style typed for one voice model is not sent with a model that has none", async () => {
  const [kokoro, vox] = [model("Kokoro-82M"), model("VoxCPM2")];
  const page = await audioPage({ here: [kokoro, vox], opened: vox });
  await page.type("Hello there");
  await page.act(() => page.find("ToolOptions")[0].props.onPanel("voice-design", { instructions: "angry pirate" }));
  await page.press();
  assert.equal(page.world.made.at(-1)!.style, "angry pirate");
  await wait(800);
  await page.pick(kokoro);
  await page.act(() => page.world.loads.at(-1)!.finish());
  await page.press();
  assert.deepEqual([page.world.made.at(-1)!.model, page.world.made.at(-1)!.style], [kokoro, undefined]);
});

test("Use again brings back the language of a Supertonic clip", async () => {
  const supertonic = model("Supertonic-3");
  const page = await audioPage({ here: [supertonic], opened: supertonic });
  const { steps } = page.find("SimplePage")[0].props.page;
  await page.act(() =>
    steps(null, {
      id: "c", workflow: "speak", model: supertonic, prompt: "Bonjour",
      settings: { language: "fr", options: { voice: "F1" }, seed: 3 },
    }).find(({ id }: { id: string }) => id === "again").run(),
  );
  await page.press();
  await page.settle();
  assert.deepEqual([page.world.made.at(-1)!.text, page.world.made.at(-1)!.language], ["Bonjour", "fr"]);
});

test("a language that came with a voice goes with it, a chosen one stays", async () => {
  const { useAudioCloneStore } = await import("../src/features/audio/stores/audio-clone-store.ts");
  const store = () => useAudioCloneStore.getState();
  const voice = (id: string, language?: string) =>
    ({ kind: "voice", id, name: id, durationS: 9, transcript: "words", language }) as never;
  store().adoptReference(voice("it", "Italian"));
  assert.equal(store().language, "Italian");
  store().adoptReference(voice("en", "English"));
  assert.equal(store().language, "English");
  store().adoptReference(null);
  store().adoptReference(voice("mine"));
  assert.equal(store().language, "");
  store().setLanguage("German");
  store().adoptReference(voice("it", "Italian"));
  assert.equal(store().language, "German");
  store().adoptReference(null);
  store().setLanguage("");
});

test("recording takes the place of an upload that is still on its way", async () => {
  const uploads: (() => void)[] = [];
  const tracks = { stopped: 0 };
  const recorder = { state: "inactive", mimeType: "audio/webm", start() { recorder.state = "recording"; }, stop() {}, addEventListener() {} };
  const before = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [{ stop: () => (tracks.stopped += 1) }] }) } },
  });
  const opened = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: { setTimeout: () => 0, clearTimeout, setInterval: () => 0, clearInterval, addEventListener() {}, removeEventListener() {} },
  });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the hook under stubs
  const { useAudioSource } = loadWithStubs<any>(
    new URL("../src/features/audio/hooks/use-audio-source.ts", import.meta.url),
    loose({
      react: {
        ...react,
        useReducer: (reduce: (state: unknown, action: unknown) => unknown, initial: unknown) => {
          const [state, set] = react.useState(initial);
          return [state, (action: unknown) => set((now: unknown) => reduce(now, action))];
        },
      },
      "@/features/auth": { ensureAuthSessionMark: () => 0, getAuthSessionMark: () => 0 },
      "@/features/settings": { loadUploadLimitSettings: async () => ({}) },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: { getState: () => ({ micDeviceId: "default" }) },
      },
      "@/features/chat/adapters/pcm-recorder": { createAudioRecorder: () => recorder },
      "../api": {
        uploadAudioInput: (_: unknown, name: string) =>
          new Promise((done) => uploads.push(() => done({ id: name, name, duration_s: 1 }))),
        audioFileAlive: async () => true,
      },
    }, true),
    { relativePassthrough: true },
  );
  try {
    let value: { name: string } | null = null;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the hook under stubs
    let source: any;
    const view = open(() => {
      source = useAudioSource({ value, onChange: (next: { name: string } | null) => (value = next), keep: true, box: "clone" });
      return null;
    });
    await view.settle();
    void source.pickFile(new File(["x"], "big.wav"));
    await view.settle();
    assert.equal(source.status.phase, "uploading");
    await source.startRecording();
    uploads[0]!();
    await wait(10);
    await view.settle();
    assert.deepEqual([source.status.phase, value, tracks.stopped], ["recording", null, 0]);
  } finally {
    if (before) Object.defineProperty(globalThis, "navigator", before);
    if (opened) Object.defineProperty(globalThis, "window", opened);
    else Reflect.deleteProperty(globalThis, "window");
  }
});

test("a refused file leaves the picked recording usable, a lost one does not", () => {
  const picked = { id: "a" };
  const refused = { phase: "error", message: "Audio is too large." } as const;
  assert.equal(sourceErrorOf(picked, refused), null);
  assert.equal(sourceErrorOf(null, refused), "Audio is too large.");
  assert.equal(sourceErrorOf(picked, { ...refused, gone: true }), "Audio is too large.");
  assert.equal(sourceErrorOf(picked, { phase: "ready" }), null);
});

test("a short trim of a long clip counts", () => {
  const trimmed = (pick: [number, number], length: number) =>
    handler<(from: number, to: number) => boolean>("features/audio/records/range-panel.tsx", "trimmed", {
      from: pick[0] * length,
      to: pick[1] * length,
      length,
    });
  assert.equal(trimmed([0.5 / 600, 1], 600), true);
  assert.equal(trimmed([0, 1 - 1.5 / 1800], 1800), true);
  assert.equal(trimmed([0, 1], 600), false);
});

test("a file dropped while Transcribe works never replaces Studio in the browser", () => {
  for (const locked of [true, false]) {
    for (const name of ["onDragOver", "onDrop"] as const) {
      let kept = 0;
      let added = 0;
      const drop = handler<Record<string, (event: object) => void>>("features/audio/pages/transcribe-page.tsx", "dropHere", {
        locked,
        add: () => (added += 1),
      });
      drop[name]!({ dataTransfer: { types: ["Files"], files: [{}] }, preventDefault: () => (kept += 1) });
      assert.deepEqual([kept, added], [1, !locked && name === "onDrop" ? 1 : 0], `${name} ${locked}`);
    }
  }
});
