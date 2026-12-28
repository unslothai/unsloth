// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();
registerBundlerResolver();
const { useAudioEditStore } = await import(
  "../src/features/audio/stores/audio-edit-store.ts"
);
const lastPrompt = await import("../src/lib/last-prompt.ts");

const boxes = loadWithStubs<{
  EditChips: (props: unknown) => unknown;
  useLyrics: (song: unknown) => {
    shown: boolean;
    text: string;
    toggle: () => void;
  };
}>(
  new URL("../src/features/audio/simple/tool-boxes.tsx", import.meta.url),
  loose({
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/lib/last-prompt": lastPrompt,
    "../stores/audio-edit-store": { useAudioEditStore },
  }),
);

test("putting right what was heard keeps what it should say", async () => {
  Object.assign(globalThis, { requestAnimationFrame: () => 0 });
  const edit = useAudioEditStore.getState;
  let fixing = false;
  edit().setSource({ kind: "input", id: "a", name: "a.wav", durationS: 3 });
  edit().setTranscript("I like old cats", "a");
  const view = open(boxes.EditChips, () => ({
    edit: {
      source: edit().source,
      transcript: edit().transcript,
      transcriber: {},
    },
    listener: { ready: true, arriving: null },
    fixing,
    onFixing: (next: boolean) => {
      fixing = next;
    },
  }));
  const press = async (name: string) => {
    await view.settle();
    view.find("button", { "aria-label": name })[0].props.onClick();
  };
  edit().setEdited("I love two old dogs");
  await press("It heard this wrong");
  edit().setTranscript("I like cold cats", "a");
  await press("The words are right");
  assert.equal(fixing, false);
  assert.equal(edit().transcript, "I like cold cats");
  assert.equal(edit().edited, "I love two old dogs");
});

test("lyrics that were put away come back, also after a reload", async (t) => {
  // It focuses the field a moment later.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let lyrics = "[Verse]\nTwo hours of work";
  const visit = async () => {
    let song = {} as ReturnType<typeof boxes.useLyrics>;
    const view = open(() => {
      song = boxes.useLyrics({
        rule: null,
        lyrics,
        onLyrics: (next: string) => {
          lyrics = next;
        },
      });
      return null;
    });
    await view.settle();
    const toggle = async () => {
      song.toggle();
      await view.settle();
      return song.shown;
    };
    return { toggle };
  };
  const before = await visit();
  assert.equal(await before.toggle(), false);
  assert.equal(lyrics, "");
  const after = await visit();
  assert.equal(await after.toggle(), true);
  assert.equal(lyrics, "[Verse]\nTwo hours of work");
});
