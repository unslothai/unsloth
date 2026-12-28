// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SIZE = 60;
interface Bar {
  kind: string;
  left: number;
  top: number;
  height: number;
}

/** Where the player stands in a window with these bars in it. */
async function place([width, height]: [number, number], bars: Bar[]) {
  const box = ({ left, top, height: tall }: Bar) => ({
    left,
    top,
    height: tall,
    bottom: top + tall,
  });
  const watcher = class {
    observe() {}
    disconnect() {}
  };
  Object.assign(globalThis, {
    window: { innerWidth: width, innerHeight: height },
    ResizeObserver: watcher,
    MutationObserver: watcher,
    document: {
      documentElement: {},
      body: {},
      querySelector: () => null,
      querySelectorAll: (selector: string) =>
        bars
          .filter(({ kind }) => selector.split(", ").includes(kind))
          .map((bar) => ({
            matches: (kind: string) => kind === bar.kind,
            getBoundingClientRect: () => box(bar),
          })),
    },
  });
  const known: Record<string, unknown> = {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@tanstack/react-router": {
      useNavigate: () => () => undefined,
      useRouterState: () => "/library",
    },
    "@/features/library/audio-playback": {
      SKIP_S: 10,
      usePlayback: () => ({
        track: { id: "voice:a", name: "Ada" },
        playing: true,
        ended: false,
        duration: 9,
      }),
    },
    "@/features/library/store": { useLibraryStore: () => [] },
    "../components/waveform-peaks": { formatSeconds: String },
    "./clock": { useClock: () => 0 },
    "../simple/player": { useTrackSound: () => null },
  };
  const { default: NowPlaying } = loadWithStubs<{ default: () => unknown }>(
    new URL("../src/features/audio/records/now-playing.tsx", import.meta.url),
    new Proxy(known, {
      has: () => true,
      get: (_target, path: string) =>
        known[path] ?? new Proxy({}, { get: (_t, name) => String(name) }),
    }),
  );
  const view = open(NowPlaying);
  await view.settle();
  const { style } = view.find("section")[0].props;
  return {
    left: style.left as number,
    top: height - style.bottom - SIZE,
    bottom: height - style.bottom,
  };
}

test("on a phone the player stands above the bar of what is selected", async () => {
  const bar = { kind: "[data-bottom-bar]", left: 16, top: 760, height: 52 };
  assert.ok((await place([390, 844], [bar])).bottom <= bar.top);
  assert.ok(
    (await place([390, 844], [])).bottom > bar.top,
    "in the corner without it",
  );
});

test("the player keeps off the recipe's zoom buttons", async () => {
  const zoom = { kind: "[data-bottom-bar]", left: 16, top: 740, height: 44 };
  assert.ok((await place([1280, 800], [zoom])).bottom <= zoom.top);
});

test("a new chat's box in the middle of the page does not move the player", async () => {
  const composer = {
    kind: ".aui-composer-root",
    left: 20,
    top: 320,
    height: 120,
  };
  assert.deepEqual(
    await place([1280, 800], [composer]),
    await place([1280, 800], []),
  );
});

test("every bar at the foot of a page tells the player it is there", () => {
  for (const file of [
    "components/gallery-strip-parts.tsx",
    "features/library/library-page.tsx",
    "features/library/chats/chats-library.tsx",
    "features/recipe-studio/components/controls/viewport-controls.tsx",
  ])
    assert.equal(readSrc(file).match(/data-bottom-bar=""/g)?.length, 1, file);
});
