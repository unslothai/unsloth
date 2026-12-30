// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Replace from "../src/features/audio/replace-text.ts";
import { readLastPrompt, saveLastPrompt } from "../src/lib/last-prompt.ts";
import { audioPage } from "./helpers/audio-page.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const undo: (() => void)[] = [];
const { replaceText } = loadWithStubs<typeof Replace>(
  new URL("../src/features/audio/replace-text.ts", import.meta.url),
  {
    "@/lib/toast": {
      toast: (_said: string, { action }: { action: { onClick: () => void } }) =>
        undo.push(action.onClick),
    },
  },
);

const fields = (...now: string[]) => ({
  now,
  put: (...next: string[]) =>
    replaceText(
      ...next.map((text, i) => ({
        before: now[i],
        text,
        put: (words: string) => {
          now[i] = words;
        },
      })),
    ),
});

test("text that is replaced comes back with Undo", () => {
  const music = fields("[Verse]\nMine", "");
  music.put("[Verse]\nTheirs", "Slow cumbia");
  assert.deepEqual(music.now, ["[Verse]\nTheirs", "Slow cumbia"]);
  undo.pop()?.();
  assert.deepEqual(music.now, ["[Verse]\nMine", ""]);
});

test("using a Speech example lets Undo restore the stored script", async () => {
  const page = await audioPage();
  const useExample = () => page.act(() => page.find("SimplePage")[0].props.onUse("Try this."));
  const script = () => [page.find("SpeechBox")[0].props.text, readLastPrompt("audio")];
  await useExample();
  await useExample();
  assert.equal(page.world.actions.length, 0);
  const draft = "First line.\nSecond line.";
  await page.type(draft);
  saveLastPrompt("audio", "Draft from another tab");
  await useExample();
  assert.deepEqual(script(), ["Try this.", "Try this."]);
  const action = page.world.actions.at(-1);
  assert.equal(action?.label, "Undo");
  await page.act(() => action?.onClick());
  assert.deepEqual(script(), [draft, draft]);
});
