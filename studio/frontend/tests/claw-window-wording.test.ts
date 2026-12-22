// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { approvalAction, approvalOrigin } from "../src/features/claw/approval-text.ts";
import {
  CLAW_COMMANDS,
  isHelpCommand,
  isSkillsCommand,
  matchingCommands,
} from "../src/features/claw/commands.ts";
import { clawTime, firstStartZone } from "../src/features/claw/time-zone.ts";
import { readText } from "./helpers/kit.ts";

test("an approval names its action in words, not the tool's internal name", () => {
  const key = (tool: string, kind: "tool" | "browser" = "tool") => approvalAction({ kind, tool });
  assert.deepEqual(key("terminal"), { id: "terminal" });
  assert.deepEqual(key("python"), { id: "python" });
  assert.deepEqual(key("edit_file"), { id: "editFile" });
  assert.deepEqual(key("web_search"), { id: "webSearch" });
  assert.deepEqual(key("mcp__github__create_issue"), {
    id: "mcp",
    values: { server: "github", tool: "create_issue" },
  });
  assert.deepEqual(key("browser", "browser"), { id: "browser" });
  assert.deepEqual(key("something_new"), {
    id: "other",
    values: { tool: "something_new" },
  });
  assert.deepEqual(approvalOrigin({ kind: "tool", origin: "job:gguf-watch" }), {
    id: "job",
    values: { name: "gguf-watch" },
  });
  assert.equal(approvalOrigin({ kind: "tool", origin: "heartbeat" }).id, "heartbeat");
  assert.equal(approvalOrigin({ kind: "tool", origin: "chat" }).id, "chat");
});

test("typing / lists the commands, and the list narrows as the command is typed", () => {
  assert.equal(matchingCommands("/").length, CLAW_COMMANDS.length);
  assert.deepEqual(
    matchingCommands("/r").map((item) => item.command),
    ["/run", "/resume", "/research", "/retry"],
  );
  assert.deepEqual(matchingCommands("/run gguf"), []);
  assert.deepEqual(matchingCommands("hello /run"), []);
  assert.deepEqual(matchingCommands("/zzz"), []);
  assert.equal(isHelpCommand("/help"), true);
  assert.equal(isHelpCommand(" /help "), true);
  assert.equal(isHelpCommand("/helpme"), false);
  assert.equal(isSkillsCommand(" /Skills "), true);
  assert.equal(isSkillsCommand("/skills weekly"), false);
});

test("the window's commands are the ones the backend answers, in its order", () => {
  const backend = readText("../../backend/core/claw/commands.py");
  const help = /HELP = \(([\s\S]*?)\n\)/.exec(backend)?.[1] ?? "";
  const listed = [...help.matchAll(/\/([a-z]+)/g)].map((match) => `/${match[1]}`);
  assert.deepEqual(
    CLAW_COMMANDS.map((item) => item.command),
    [...new Set(listed)],
  );
});

test("a first start gets this computer's zone unless the claw ran before or a zone was chosen", () => {
  assert.equal(firstStartZone({ configured: false, timezone: "UTC" }, "Europe/Berlin"), "Europe/Berlin");
  assert.equal(firstStartZone({ configured: true, timezone: "UTC" }, "Europe/Berlin"), null);
  assert.equal(firstStartZone({ configured: false, timezone: "Asia/Tokyo" }, "Europe/Berlin"), null);
  assert.equal(firstStartZone({ configured: false, timezone: "UTC" }, "UTC"), null);
  assert.equal(firstStartZone(null, "Europe/Berlin"), null);
});

test("a run's time is in the claw's zone, 24-hour", () => {
  const at = Date.UTC(2026, 11, 17, 2, 52);
  assert.match(clawTime(at, "Europe/Berlin", at), /03:52/);
  assert.match(clawTime(at, "UTC", at), /02:52/);
  assert.doesNotMatch(clawTime(at, "UTC", at), /AM|PM/);
  assert.equal(clawTime(null, "UTC", at), "");
});

test("a failed or waiting run says why and when, not an internal code", async () => {
  const pane = readText("../src/features/claw/jobs/run-labels.ts");
  const codes = [...pane.matchAll(/case "([a-z_]+)":/g)].map((match) => match[1]);
  const engine = readText("../../backend/core/claw/engine.py");
  const transient = /TRANSIENT_CODES = frozenset\(\{([^}]*)\}/.exec(engine)?.[1] ?? "";
  assert.match(transient, /"no_model"/);
  for (const code of ["no_model", "model_not_loaded", "timeout", "cancelled", "interrupted"]) {
    assert.ok(codes.includes(code), code);
  }
  assert.match(pane, /run\.retry_at\s*\?\s*t\("claw\.jobs\.outcome\.retrying"/);
});

test("the window's schedule examples are ones the backend's parser lists", () => {
  const dialog = readText("../src/features/claw/jobs/claw-job-dialog.tsx");
  const list = /const EXAMPLES = \[([\s\S]*?)\];/.exec(dialog)?.[1] ?? "";
  const examples = [...list.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
  const parser = readText("../../backend/core/claw/schedule_text.py").replace(/"\n\s+"/g, "");
  assert.equal(examples.length, 5);
  for (const example of examples) assert.ok(parser.includes(`'${example}'`), example);
});
