// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Replace from "../src/features/audio/replace-text.ts";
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

/** The two fields of Music, with `now` in them. */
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

test("nothing is said where nothing is lost", () => {
  fields("", " ").put("Hello", "Slow");
  fields("Hello ").put("Hello");
  assert.equal(undo.length, 0);
});
