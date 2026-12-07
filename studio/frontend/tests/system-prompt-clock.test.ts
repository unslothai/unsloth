// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  SYSTEM_PROMPT_CLOCK_MINUTES_KEY,
  resetSystemPromptClocks,
  systemPromptClock,
} from "../src/features/chat/utils/system-prompt-clock.ts";
import { readSrc } from "./helpers/kit.ts";

const MINUTE = 60_000;

function withStorage<T>(values: Record<string, string>, run: () => T): T {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: { getItem: (key: string) => values[key] ?? null },
  });
  try {
    return run();
  } finally {
    if (previous) Object.defineProperty(globalThis, "localStorage", previous);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
}

test("a chat keeps one instant across sends within the hour", () => {
  resetSystemPromptClocks();
  const first = new Date(2026, 11, 5, 10, 0, 7);
  assert.equal(systemPromptClock("chat-a", first).getTime(), first.getTime());
  for (const later of [1, 17, 59]) {
    const now = new Date(first.getTime() + later * MINUTE + 3_000);
    assert.equal(systemPromptClock("chat-a", now).getTime(), first.getTime());
  }
});

test("the instant refreshes after an hour, on a new local date, and if the clock goes back", () => {
  resetSystemPromptClocks();
  const first = new Date(2026, 11, 5, 10, 0, 0);
  systemPromptClock("chat-a", first);
  const hourLater = new Date(first.getTime() + 60 * MINUTE);
  assert.equal(systemPromptClock("chat-a", hourLater).getTime(), hourLater.getTime());

  resetSystemPromptClocks();
  const late = new Date(2026, 11, 5, 23, 50, 0);
  systemPromptClock("chat-b", late);
  const pastMidnight = new Date(2026, 11, 6, 0, 5, 0);
  assert.equal(systemPromptClock("chat-b", pastMidnight).getTime(), pastMidnight.getTime());

  const earlier = new Date(pastMidnight.getTime() - 5 * MINUTE);
  assert.equal(systemPromptClock("chat-b", earlier).getTime(), earlier.getTime());
});

test("chats are independent and a send without a chat id uses the live time", () => {
  resetSystemPromptClocks();
  const t0 = new Date(2026, 11, 5, 9, 0, 0);
  const t1 = new Date(2026, 11, 5, 9, 10, 0);
  systemPromptClock("chat-a", t0);
  assert.equal(systemPromptClock("chat-b", t1).getTime(), t1.getTime());
  assert.equal(systemPromptClock("chat-a", t1).getTime(), t0.getTime());
  assert.equal(systemPromptClock(undefined, t1).getTime(), t1.getTime());
  assert.equal(systemPromptClock("", t1).getTime(), t1.getTime());
});

test("the storage setting changes the window, and 0 restores per-send resolution", () => {
  resetSystemPromptClocks();
  const t0 = new Date(2026, 11, 5, 9, 0, 0);
  const t1 = new Date(t0.getTime() + 2_000);
  withStorage({ [SYSTEM_PROMPT_CLOCK_MINUTES_KEY]: "0" }, () => {
    systemPromptClock("chat-a", t0);
    assert.equal(systemPromptClock("chat-a", t1).getTime(), t1.getTime());
  });
  resetSystemPromptClocks();
  withStorage({ [SYSTEM_PROMPT_CLOCK_MINUTES_KEY]: "5" }, () => {
    systemPromptClock("chat-a", t0);
    const four = new Date(t0.getTime() + 4 * MINUTE);
    const six = new Date(t0.getTime() + 6 * MINUTE);
    assert.equal(systemPromptClock("chat-a", four).getTime(), t0.getTime());
    assert.equal(systemPromptClock("chat-a", six).getTime(), six.getTime());
  });
  resetSystemPromptClocks();
  withStorage({ [SYSTEM_PROMPT_CLOCK_MINUTES_KEY]: "garbage" }, () => {
    systemPromptClock("chat-a", t0);
    assert.equal(
      systemPromptClock("chat-a", new Date(t0.getTime() + 30 * MINUTE)).getTime(),
      t0.getTime(),
    );
  });
});

test("every instruction path resolves variables from the chat's clock", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.doesNotMatch(adapter, /resolveSystemPromptVariables\([^)]*\)\s*{[^}]*const now = new Date\(\)/s);
  const calls = [...adapter.matchAll(/resolveSystemPromptVariables\(([\s\S]*?)\)/g)]
    .map((match) => match[1])
    .filter((args) => !args.includes(": string"));
  assert.ok(calls.length >= 3, `expected the global, chat and recount calls, got ${calls.length}`);
  for (const args of calls) {
    assert.match(args, /,\s*(clock|now),?\s*$/);
  }
  assert.equal(
    [...adapter.matchAll(/const clock = systemPromptClock\(threadId\);/g)].length,
    2,
  );
  assert.doesNotMatch(adapter, /resolveGlobalSystemPrompt\(\)/);
});
