// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { approvalAction, approvalOrigin } from "../src/features/claw/approval-text.ts";
import { CLAW_COMMANDS, isClawCommand, isHelpCommand } from "../src/features/claw/commands.ts";
import { clawDay, firstStartZone } from "../src/features/claw/time-zone.ts";
import { readText } from "./helpers/kit.ts";

test("an approval names its action and where it came from, not the tool's internal name", () => {
  const values = { server: "github", tool: "create_issue" };
  for (const [tool, action] of [
    ["terminal", { id: "terminal" }],
    ["mcp__github__create_issue", { id: "mcp", values }],
    ["something_new", { id: "other", values: { tool: "something_new" } }],
  ] as const) {
    assert.deepEqual(approvalAction({ kind: "tool", tool }), action);
  }
  const named = approvalAction({ kind: "tool", tool: "mcp__d7bf__find", server: "Stock" });
  assert.deepEqual(named, { id: "mcp", values: { server: "Stock", tool: "find" } });
  const origin = approvalOrigin({ kind: "tool", origin: "job:gguf-watch" });
  assert.deepEqual(origin, { id: "job", values: { name: "gguf-watch" } });
});

test("slash text without files is a command", () => {
  assert.deepEqual([" /help ", "/helpme"].map(isHelpCommand), [true, false]);
  const texts = ["  /new  ", "see /tmp/x", "/ not a command"];
  assert.deepEqual(texts.map((text) => isClawCommand(text, 0)), [true, false, false]);
  assert.equal(isClawCommand("/status", 1), false);
});

test("the window's commands are the ones the backend answers, in its order", () => {
  const backend = readText("../../backend/core/claw/commands.py");
  const help = /HELP = \(([\s\S]*?)\n\)/.exec(backend)?.[1] ?? "";
  const listed = new Set([...help.matchAll(/\/[a-z]+/g)].map((match) => match[0]));
  assert.deepEqual(CLAW_COMMANDS.map((item) => item.command), [...listed]);
});

test("a first start gets this computer's zone unless the claw ran before or a zone was chosen", () => {
  for (const [configured, timezone, here, expected] of [
    [false, "UTC", "Europe/Berlin", "Europe/Berlin"],
    [true, "UTC", "Europe/Berlin", null],
    [false, "Asia/Tokyo", "Europe/Berlin", null],
    [false, "UTC", "UTC", null],
  ] as const) {
    assert.equal(firstStartZone({ configured, timezone }, here), expected);
  }
});

test("run history is headed by the day in the agent's zone", () => {
  const now = Date.UTC(2026, 11, 18, 5);
  const day = (ms: number, zone: string) => clawDay(ms, zone, "en", now);
  const evening = now - 6 * 3_600_000;
  assert.equal(day(now, "UTC").near, "today");
  assert.equal(day(evening, "UTC").near, "yesterday");
  assert.equal(day(evening, "America/Los_Angeles").near, "today");
  assert.equal(day(now - 5 * 86_400_000, "UTC").label, "Sunday, December 13");
});
