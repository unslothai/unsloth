// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";

import { formatSeconds } from "../src/features/audio/components/waveform-peaks.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const src = (path: string) => new URL(`../src/features/audio/${path}`, import.meta.url);
const anything = (own: Record<string, unknown>) =>
  new Proxy(own, {
    has: () => true,
    get: (from, name) => from[String(name)] ?? new Proxy({}, { get: (_, part) => String(part) }),
  });

function clock(t: TestContext) {
  let seconds = 0;
  t.mock.timers.enable({ apis: ["setInterval"] });
  return {
    playbackSeconds: () => seconds,
    pass: (ms: number) => {
      for (let i = 0; i < ms; i += 200) {
        seconds += 0.2;
        t.mock.timers.tick(200);
      }
    },
  };
}

test("the player card asks for a drawing once a second, none on a hidden page, and comes back at the right time", async (t) => {
  const { playbackSeconds, pass } = clock(t);
  let shown = true;
  const values: unknown[] = [];
  const counting = {
    ...react,
    useState: (first: unknown) => {
      const [value, set] = react.useState(first);
      return [
        value,
        (next: unknown) => {
          if (typeof next === "number" && next !== values.at(-1)) values.push(next);
          set(next);
        },
      ];
    },
  };
  const playback = { playing: true, ended: false, duration: 90, track: { id: "a", name: "A" }, rate: 1 };
  const { Player } = loadWithStubs<{ Player: (props: object) => unknown }>(
    src("simple/player.tsx"),
    anything({
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/features/library/audio-playback": { usePlayback: () => playback, SPEEDS: [1], SKIP_S: 10 },
      "@/features/library/store": { useLibraryStore: () => [] },
      "@/lib/utils": { cn: () => "" },
      "../components/waveform-peaks": { formatSeconds },
      "../records/record-sound": { useBlobSound: () => null, useItemOutline: () => null },
      "../records/clock": loadWithStubs(src("records/clock.ts"), {
        react: counting,
        "@/features/library/audio-playback": { playbackSeconds, usePlayback: () => playback },
      }),
      "./source-context": { useAudioPageShown: () => shown },
    }),
  );
  const page = open(Player);
  const time = () =>
    page
      .find("span")
      .map(({ props }) => props.children)
      .find((children) => Array.isArray(children) && children[1] === " of ")?.[0];
  await page.settle();
  pass(4000);
  await page.settle();
  assert.deepEqual(values, [0, 1, 2, 3, 4]);
  assert.equal(time(), formatSeconds(playbackSeconds()));
  shown = false;
  await page.settle();
  values.length = 0;
  pass(5000);
  assert.deepEqual(values, []);
  shown = true;
  await page.settle();
  assert.equal(time(), "0:09");
  pass(1000);
  await page.settle();
  assert.equal(time(), "0:10");
  page.close();
});

test("a wave without a width stops its frames and starts again with one", () => {
  let asked = 0;
  Object.assign(globalThis, {
    requestAnimationFrame: () => (asked += 1),
    cancelAnimationFrame: () => undefined,
  });
  const at = { width: 0 };
  const { Wave } = loadWithStubs<{ Wave: (props: object) => unknown }>(src("simple/wave.tsx"), {
    react: {
      useEffect: (run: () => unknown, deps?: unknown[]) => deps || run(),
      useMemo: (make: () => unknown) => make(),
      useRef: (first: unknown) => ({ current: first }),
      useState: (first: unknown) => [first, () => undefined],
    },
    "react/jsx-runtime": jsxRuntime,
    "@/features/library/audio-playback": { playbackSeconds: () => 3, onPlaybackChange: () => () => undefined },
    "@/lib/utils": { cn: () => "" },
    "../components/waveform-peaks": { formatSeconds: String },
    "./use-box-size": { useBoxSize: () => [null, at] },
  });
  const props = { sound: null, length: 60, loaded: true, playing: true, height: 20, name: "a" };
  Wave(props);
  assert.equal(asked, 0);
  at.width = 200;
  Wave(props);
  assert.equal(asked, 1);
});
