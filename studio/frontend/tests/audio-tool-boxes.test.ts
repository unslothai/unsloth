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
  StartChips: (props: unknown) => unknown;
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

test("lyrics that were put away come back, also after a reload", async (t) => {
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

test("the story and podcast menu opens its page once the menu is gone", async () => {
  const opened: string[] = [];
  const view = open(boxes.StartChips, () => ({
    hint: null,
    tight: false,
    onStory: () => opened.push("story"),
    onPodcast: () => opened.push("podcast"),
  }));
  await view.settle();
  const [content] = view.find("DropdownMenuContent");
  const [story, podcast] = view.find("DropdownMenuItem");
  for (const [item, page] of [
    [podcast, "podcast"],
    [story, "story"],
  ] as const) {
    opened.length = 0;
    item.props.onSelect();
    assert.deepEqual(opened, []);
    content.props.onCloseAutoFocus();
    assert.deepEqual(opened, [page]);
    content.props.onCloseAutoFocus();
    assert.deepEqual(opened, [page]);
  }
});

test("the story and podcast menu closes when a wider box hides its button", async (t) => {
  const { ResizeObserver: before } = globalThis;
  t.after(() => {
    globalThis.ResizeObserver = before;
  });
  let resized: (width: number) => void = () => assert.fail("observer not created");
  let observed: unknown;
  globalThis.ResizeObserver = class {
    constructor(run: (entries: { contentRect: { width: number } }[]) => void) {
      resized = (width) => run([{ contentRect: { width } }]);
    }
    observe(button: unknown) {
      observed = button;
    }
    disconnect() {
      observed = null;
    }
  } as unknown as typeof ResizeObserver;
  const view = open(boxes.StartChips, () => ({ hint: null, tight: false }));
  await view.settle();
  const menu = () => view.find("DropdownMenu")[0].props;
  const button = {};
  (view.find("button", { "aria-label": "Story or podcast" })[0].props.ref ?? {}).current = button;
  menu().onOpenChange?.(true);
  await view.settle();
  assert.equal(observed, button);
  resized(36);
  await view.settle();
  assert.equal(menu().open, true);
  resized(0);
  await view.settle();
  assert.equal(menu().open, false);
  assert.equal(observed, null);
});
