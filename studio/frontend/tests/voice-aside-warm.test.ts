// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createWarmJoin } from "../src/features/chat/voice/aside-warm.ts";
import { readSrc } from "./helpers/kit.ts";

test("the loaded and the loading-ended effects firing together run one warm-up per voice", async () => {
  const join = createWarmJoin();
  let runs = 0;
  let release!: () => void;
  const warm = () => {
    runs++;
    return new Promise<void>((r) => {
      release = r;
    });
  };
  const a = join("kokoro:af_heart", warm);
  const b = join("kokoro:af_heart", warm);
  assert.equal(a, b);
  assert.equal(runs, 1);
  release();
  await a;
  // Done: the next call warms again (cached lines are skipped inside the warm-up itself).
  await join("kokoro:af_heart", async () => {
    runs++;
  });
  assert.equal(runs, 2);
});

test("another voice gets its own warm-up, and a failed one does not stick", async () => {
  const join = createWarmJoin();
  let runs = 0;
  await assert.rejects(
    join("a", async () => {
      runs++;
      throw new Error("synth");
    }),
  );
  await join("a", async () => {
    runs++;
  });
  await join("b", async () => {
    runs++;
  });
  assert.equal(runs, 3);
});

test("the TTS player's warmAsides goes through the per-voice join", () => {
  const player = readSrc("features/chat/hooks/use-tts-player.ts");
  assert.match(
    player,
    /warmJoinRef\.current\(currentVoiceKey\(\), async \(\) => \{/,
  );
});
