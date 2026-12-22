// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { approvalAction, approvalOrigin } from "../src/features/claw/approval-text.ts";
import {
  CLAW_COMMANDS,
  isClawCommand,
  isHelpCommand,
  isSkillsCommand,
  matchingCommands,
} from "../src/features/claw/commands.ts";
import { clawDay, clawTime, firstStartZone } from "../src/features/claw/time-zone.ts";
import { readText } from "./helpers/kit.ts";

test("an approval names its action and where it came from, not the tool's internal name", () => {
  const mcp = { server: "github", tool: "create_issue" };
  for (const [tool, id, values] of [
    ["terminal", "terminal"],
    ["python", "python"],
    ["edit_file", "editFile"],
    ["web_search", "webSearch"],
    ["mcp__github__create_issue", "mcp", mcp],
    ["something_new", "other", { tool: "something_new" }],
  ] as const) {
    assert.deepEqual(approvalAction({ kind: "tool", tool }), values ? { id, values } : { id });
  }
  assert.deepEqual(approvalAction({ kind: "browser", tool: "browser" }), { id: "browser" });
  const origin = (from: string) => approvalOrigin({ kind: "tool", origin: from });
  assert.deepEqual(origin("job:gguf-watch"), { id: "job", values: { name: "gguf-watch" } });
  assert.equal(origin("heartbeat").id, "heartbeat");
  assert.equal(origin("chat").id, "chat");
});

test("typing / lists the commands, and slash text without files is one", () => {
  const matching = (text: string) => matchingCommands(text).map((item) => item.command);
  assert.equal(matching("/").length, CLAW_COMMANDS.length);
  assert.deepEqual(matching("/r"), ["/run", "/resume", "/research", "/retry"]);
  for (const text of ["/run gguf", "hello /run", "/zzz"]) assert.deepEqual(matching(text), []);
  for (const [check, yes, no] of [
    [isHelpCommand, " /help ", "/helpme"],
    [isSkillsCommand, " /Skills ", "/skills weekly"],
    [(text: string) => isClawCommand(text, 0), "  /new  ", "see /tmp/x"],
    [(text: string) => isClawCommand(text, 0), "/status", "/ not a command"],
  ] as const) {
    assert.deepEqual([check(yes), check(no)], [true, false]);
  }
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
  assert.equal(firstStartZone(null, "Europe/Berlin"), null);
});

test("a run's time is in the claw's zone and the reader's clock", () => {
  const at = Date.UTC(2026, 11, 17, 14, 52);
  assert.match(clawTime(at, "Europe/Berlin", "en", at), /^(15:52|3:52\sPM)$/);
  assert.match(clawTime(at, "UTC", "en", at), /^(14:52|2:52\sPM)$/);
  assert.equal(clawTime(null, "UTC", "en", at), "");
});

test("run history is headed by the day in the agent's zone", () => {
  const now = Date.UTC(2026, 11, 18, 5);
  const day = (ms: number, zone: string) => clawDay(ms, zone, "en", now);
  assert.equal(day(now, "UTC").near, "today");
  assert.equal(day(now - 6 * 3_600_000, "UTC").near, "yesterday");
  assert.equal(day(now - 6 * 3_600_000, "America/Los_Angeles").near, "today");
  const older = day(now - 5 * 86_400_000, "UTC");
  assert.deepEqual([older.near, older.label], [null, "Sunday, December 13"]);
});
