// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { useAudioEditStore } = loadWithStubs<
  typeof import("../src/features/audio/stores/audio-edit-store.ts")
>(
  new URL("../src/features/audio/stores/audio-edit-store.ts", import.meta.url),
  loose({}),
);

test("a recording is listened to once a model that listens is here, whichever tool is open", async () => {
  const heard: string[] = [];
  const { useEditGeneration } = loadWithStubs<{
    useEditGeneration: (host: unknown) => unknown;
  }>(
    new URL(
      "../src/features/audio/hooks/use-edit-generation.ts",
      import.meta.url,
    ),
    loose(
      {
        react,
        "../stores/audio-edit-store": { useAudioEditStore },
        "../tools/registry": { audioToolPanelsFor: () => [] },
        "./use-reference-transcribe": {
          useReferenceTranscribe: () => ({
            transcribing: false,
            transcribe: async ({ id }: { id: string }) => void heard.push(id),
          }),
        },
      },
      true,
    ),
    { relativePassthrough: true },
  );
  useAudioEditStore
    .getState()
    .setSource({ kind: "clip", id: "a", name: "a.wav", durationS: 3 });
  let sttReady = false;
  const view = open(() => {
    useEditGeneration({
      status: null,
      audioOptionValues: {},
      sttRepo: null,
      sttReady,
    });
    return null;
  });
  await view.settle();
  assert.deepEqual(heard, []);
  sttReady = true;
  await view.settle();
  assert.deepEqual(heard, ["a"]);
  // Once is enough, also when nothing was heard.
  sttReady = false;
  await view.settle();
  sttReady = true;
  await view.settle();
  assert.deepEqual(heard, ["a"]);
});
