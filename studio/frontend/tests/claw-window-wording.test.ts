// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { approvalAction, approvalOrigin } from "../src/features/claw/approval-text.ts";
import {
  CLAW_COMMANDS,
  isHelpCommand,
  matchingCommands,
} from "../src/features/claw/commands.ts";
import { clawTime, firstStartZone } from "../src/features/claw/time-zone.ts";
import { readSrc, readText } from "./helpers/kit.ts";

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
    ["/run", "/resume", "/retry"],
  );
  assert.deepEqual(matchingCommands("/run gguf"), []);
  assert.deepEqual(matchingCommands("hello /run"), []);
  assert.deepEqual(matchingCommands("/zzz"), []);
  assert.equal(isHelpCommand("/help"), true);
  assert.equal(isHelpCommand(" /help "), true);
  assert.equal(isHelpCommand("/helpme"), false);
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

test("a run's time is the same in Jobs and in the conversation: the claw's zone, 24-hour", () => {
  const at = Date.UTC(2026, 11, 17, 2, 52);
  assert.match(clawTime(at, "Europe/Berlin", at), /03:52/);
  assert.match(clawTime(at, "UTC", at), /02:52/);
  assert.doesNotMatch(clawTime(at, "UTC", at), /AM|PM/);
  assert.equal(clawTime(null, "UTC", at), "");
  const header = readSrc("features/claw/chat/message-parts.tsx");
  assert.match(header, /clawTime\(delivery\.at, zone\)/);
  const jobs = readSrc("features/claw/jobs/claw-jobs-pane.tsx");
  assert.match(jobs, /clawTime\(ms, zone\)/);
});

test("the full-access dialog uses the claw's own words, not Chat's 'without asking'", () => {
  const dialog = readSrc("features/claw/settings/access-select.tsx");
  assert.doesNotMatch(dialog, /permissionMenu\.fullAccess\.description/);
  assert.doesNotMatch(dialog, /permissionMenu\.fullAccess\.confirm/);
  assert.match(dialog, /claw\.settings\.access\.confirmBody/);
  assert.match(dialog, /claw\.settings\.access\.confirmButton/);
});

test("a set-up claw without a conversation shows Start, never a blank tab", () => {
  const stage = readSrc("features/claw/chat/claw-stage.tsx");
  assert.match(stage, /\) : \(\s*\/\/ Set up, but no conversation yet[\s\S]*?<ClawStoppedStand \/>/);
});

test("the approval tray is there only while something waits, and says how many in words", () => {
  const tray = readSrc("features/claw/chat/claw-approval-tray.tsx");
  assert.match(tray, /if \(open\.length === 0\) return null;/);
  assert.match(tray, /claw\.approvals\.trayButton/);
});

test("the header's browser button says the claw browses there, and Start and Stop name the claw", () => {
  const header = readSrc("features/claw/chat/claw-header.tsx");
  assert.match(header, /claw\.header\.browserPanel/);
  assert.match(header, /claw\.actions\.stop", \{ name \}/);
  assert.match(header, /title=\{t\("claw\.actions\.stopHint"\)\}/);
  const toggle = readSrc("features/browser/browser-toggle.tsx");
  assert.match(toggle, /aria-label=\{ariaLabel \?\? label\}/);
});

test("a job's Run now and Resume are labelled in text, and narrow rows list the hidden columns", () => {
  const jobs = readSrc("features/claw/jobs/claw-jobs-pane.tsx");
  assert.match(jobs, /\{t\("claw\.jobs\.run"\)\}/);
  assert.match(jobs, /t\("claw\.jobs\.pause"\) : t\("claw\.jobs\.resume"\)/);
  assert.match(jobs, /data-claw-job-details=""/);
});

test("the stopped composer says jobs and heartbeat checks stop too, and offers Start", () => {
  const composer = readSrc("features/claw/chat/claw-composer.tsx");
  assert.match(composer, /export function ClawStoppedStand/);
  assert.match(composer, /claw\.composer\.stoppedHint/);
  assert.match(composer, /claw\.state\.errorNotice/);
});

test("approval settings are radio questions that say what each choice does", () => {
  const pane = readSrc("features/claw/settings/claw-settings-pane.tsx");
  for (const key of ["denyJobHint", "denyHeartbeatHint", "askJobHint", "modeAllHint", "timeoutHint"]) {
    assert.match(pane, new RegExp(`claw\\.settings\\.approvals\\.${key}`));
  }
  assert.match(pane, /<ChoiceRow\s+name="jobs"/);
  assert.match(pane, /<ChoiceRow\s+name="heartbeat"/);
});

test("a model that loads when needed is a plain status; 'No model' is only for nothing to load", () => {
  const header = readSrc("features/claw/chat/claw-header.tsx");
  assert.match(header, /model\.state === "idle"[\s\S]*?claw\.status\.modelIdle/);
  const idle = header.slice(header.indexOf('model.state === "idle"'), header.indexOf('model.state === "none"'));
  assert.doesNotMatch(idle, /amber|setPane/);
});

test("the Model row's help matches what the picker shows, and a chosen model can be cleared", () => {
  const row = readSrc("features/claw/pickers.tsx");
  assert.match(row, /value \? t\("claw\.settings\.model\.hintChosen"/);
  assert.match(row, /onClick=\{\(\) => onChange\(null\)\}/);
  assert.match(row, /claw\.settings\.model\.useLoaded/);
});
