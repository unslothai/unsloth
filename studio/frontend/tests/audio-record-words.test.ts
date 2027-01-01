// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const timing = await import("../src/features/audio/records/word-timing.ts");

const TEXT = "one two three\nfour five six\nseven eight nine";

test("while a clip is read, only the paragraph of the word is drawn again, and every word looks right", async () => {
  const frames: (() => void)[] = [];
  Object.assign(globalThis, {
    requestAnimationFrame: (run: () => void) => frames.push(run),
    cancelAnimationFrame: (id: number) => frames.splice(id - 1, 1),
  });
  let seconds = 0;
  let shown = true;
  const drawn: Props[] = [];
  const player = {
    react,
    "@/features/library/audio-playback": { playbackSeconds: () => seconds },
    "@/features/settings": { prefersReducedMotion: () => true },
    "../simple/source-context": { useAudioPageShown: () => shown },
  };
  const { RecordWords } = loadWithStubs<{ RecordWords: (props: Props) => unknown }>(
    new URL("../src/features/audio/records/record-words.tsx", import.meta.url),
    {
      react: {
        ...react,
        Fragment: "Fragment",
        // As React.memo: called again only when a property is another one.
        memo: (component: (props: Props) => unknown) => {
          const last = new Map<number, { props: Props; made: unknown }>();
          return (props: Props) => {
            const had = last.get(props.from);
            if (had && Object.keys(props).every((key) => Object.is(props[key], had.props[key])))
              return had.made;
            drawn.push(props);
            const made = component(props);
            last.set(props.from, { props, made });
            return made;
          };
        },
      },
      "react/jsx-runtime": jsxRuntime,
      "./follow-words": loadWithStubs(new URL("../src/features/audio/records/follow-words.ts", import.meta.url), player),
      "@/lib/utils": { cn: (...parts: unknown[]) => parts.filter(Boolean).join(" ") },
      "./record-name": { lyricLines: () => [] },
      "./colours": { speakerColour: () => "" },
      "../simple/use-edge-fade": { useEdgeFade: () => ({}) },
      "./word-timing": timing,
    },
  );
  const sound = { seconds: 9, fine: new Float32Array(1), pauses: [] };
  const onJump = () => undefined;
  const page = open(RecordWords, () => ({
    text: TEXT, sung: false, sound, seconds: 9, loaded: true, playing: true, onJump,
  }));
  await page.settle();
  const words = timing.timeWords(TEXT, 9, []);
  for (const [index, word] of words.entries()) {
    seconds = (word.start + word.end) / 2;
    drawn.length = 0;
    for (const run of frames.splice(0)) run();
    await page.settle();
    const spans = page.find("span").filter(({ props }) => String(props.className).includes("record-word"));
    assert.deepEqual(spans.map(({ props }) => Boolean(props["data-now"])), words.map((_, i) => i === index));
    assert.deepEqual(spans.map(({ props }) => props.className.includes("opacity-45")), words.map((_, i) => i > index));
    const paragraphs = new Set(drawn.map(({ from }) => from));
    assert.ok(index === 0 || paragraphs.has(index - (index % 3)));
    assert.ok(paragraphs.size <= (index > 0 && index % 3 === 0 ? 2 : 1), `word ${index} drew ${[...paragraphs]}`);
  }
  shown = false;
  await page.settle();
  for (const run of frames.splice(0)) run();
  assert.equal(frames.length, 0);
  seconds = (words[4].start + words[4].end) / 2;
  shown = true;
  await page.settle();
  assert.ok(page.find("span").some(({ props }) => props["data-now"] && String(props.className).includes("record-word") && props.children === words[4].text));
  assert.ok(frames.length > 0);
});
