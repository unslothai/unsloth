// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioSourceSelection } from "../src/features/audio/audio-run-request.ts";
import type { useAudioSource } from "../src/features/audio/hooks/use-audio-source.ts";
import { open, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Source = ReturnType<typeof useAudioSource>;

const uploads: { name: string; land: () => void }[] = [];
const { useAudioSource: use } = loadWithStubs<{
  useAudioSource: (host: unknown) => Source;
}>(
  new URL("../src/features/audio/hooks/use-audio-source.ts", import.meta.url),
  loose(
    {
      react: {
        ...react,
        useReducer: (
          reduce: (state: unknown, action: unknown) => unknown,
          init: unknown,
        ) => {
          const [state, set] = react.useState(init);
          return [
            state,
            (action: unknown) => set((now: unknown) => reduce(now, action)),
          ];
        },
      },
      "@/features/settings": { loadUploadLimitSettings: async () => ({}) },
      "../api": {
        uploadAudioInput: (_file: unknown, name: string) =>
          new Promise((resolve) =>
            uploads.push({
              name,
              land: () => resolve({ id: name, name, url: name, duration_s: 1 }),
            }),
          ),
      },
      "../audio-playback-links": { AudioPlaybackLinks: class {} },
      "../components/waveform-decode": {
        decodePeaks: async () => ({ peaks: [], durationS: 1 }),
      },
      "../source-audio": { openSourceAudio: () => new Promise(() => {}) },
    },
    true,
  ),
  { relativePassthrough: true },
);
URL.createObjectURL = () => "blob:x";
URL.revokeObjectURL = () => undefined;

function tool(box: string) {
  const kept: { value: AudioSourceSelection | null } = { value: null };
  const draw = async () => {
    let source = {} as Source;
    const view = open(() => {
      source = use({
        value: kept.value,
        onChange: (next: AudioSourceSelection | null) => {
          kept.value = next;
        },
        keep: true,
        box,
      });
      return null;
    });
    await view.settle();
    const add = async (name: string) => {
      void source.pickFile(new File(["x"], name));
      await view.settle();
    };
    return {
      add,
      close: view.close,
      settle: view.settle,
      phase: () => source.status.phase,
    };
  };
  return { kept, draw };
}
const land = async (name: string) => {
  uploads.find((upload) => upload.name === name)?.land();
  await new Promise((done) => setImmediate(done));
};

test("an upload goes on while another tool is open", async () => {
  const { kept, draw } = tool("one");
  const first = await draw();
  await first.add("a.wav");
  first.close();
  await land("a.wav");
  assert.equal(kept.value?.id, "a.wav");
});

test("it gives way to a recording that was added meanwhile", async () => {
  const { kept, draw } = tool("two");
  const elsewhere = tool("three");
  const other = await elsewhere.draw();
  await other.add("other.wav");
  other.close();
  const first = await draw();
  await first.add("slow.wav");
  first.close();
  const again = await draw();
  await again.add("quick.wav");
  await land("quick.wav");
  await again.settle();
  assert.equal(kept.value?.id, "quick.wav");
  assert.equal(again.phase(), "ready");
  await land("slow.wav");
  assert.equal(kept.value?.id, "quick.wav");
  await land("other.wav");
  assert.equal(elsewhere.kept.value?.id, "other.wav");
});

test("it gives way to a clip that was sent to the tool meanwhile", async () => {
  const { kept, draw } = tool("four");
  const first = await draw();
  await first.add("late.wav");
  first.close();
  kept.value = { kind: "clip", id: "song", name: "Song", durationS: 9 };
  await draw();
  await land("late.wav");
  assert.equal(kept.value?.id, "song");
});

test("every page that adds a sound keeps its upload", () => {
  for (const page of ["pages/transcribe-page.tsx", "simple/source-box.tsx"]) {
    const [, options = ""] =
      /useAudioSource\(\{(.*?)\n {2}\}\)/s.exec(
        readSrc(`features/audio/${page}`),
      ) ?? [];
    assert.match(options, /keep: true,\s+box: /, page);
  }
});

test("a late upload gives way to a recording saved after Transcribe was left", () => {
  const [, onChange] =
    /onChange: (\(next\) => .*),\n {4}active,/.exec(readSrc("features/audio/pages/transcribe-page.tsx")) ?? [];
  type Kept = { source: unknown };
  let now: Kept = { source: null };
  const setState = (change: (now: Kept) => Kept) => {
    now = change(now);
  };
  const change = new Function("useAudioTranscribeStore", `return ${onChange}`)({ setState });
  change("upload");
  assert.equal(now.source, "upload");
  change(null);
  assert.equal(now.source, null);
  now = { source: "recording" };
  change("late upload");
  assert.equal(now.source, "recording");
});
