// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A system prompt with {{$time}} or {{$now}} differs on every message, so no cached prefix survives
// it and the whole chat is processed again each turn (#21521). The editor has to say so.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const { isVolatilePromptVariable, volatilePromptVariables } = await import(
  "../src/features/chat/utils/system-prompt-volatile-variables.ts"
);

test("a prompt with only the date has nothing that changes per message", () => {
  assert.deepEqual(volatilePromptVariables(""), []);
  assert.deepEqual(volatilePromptVariables("Current date: {{$date}}"), []);
  assert.deepEqual(volatilePromptVariables("Deploying to {{ env }}"), []);
});

test("the time and the timestamp are reported, in a fixed order, once each", () => {
  assert.deepEqual(volatilePromptVariables("Current time: {{$time}}"), [
    "{{$time}}",
  ]);
  assert.deepEqual(
    volatilePromptVariables("{{$now}} then {{$time}} and {{$time}} again"),
    ["{{$time}}", "{{$now}}"],
  );
});

test("the spacing the send path accepts is matched", () => {
  assert.deepEqual(volatilePromptVariables("{{ $time }}"), ["{{$time}}"]);
  assert.deepEqual(volatilePromptVariables("{{\t$now\n}}"), ["{{$now}}"]);
});

test("text that the send path leaves alone is not reported", () => {
  assert.deepEqual(volatilePromptVariables("$time"), []);
  assert.deepEqual(volatilePromptVariables("{$time}"), []);
  assert.deepEqual(volatilePromptVariables("{{$timezone}}"), []);
  assert.deepEqual(volatilePromptVariables("{{my$time}}"), []);
});

test("only the per-message chips are marked", () => {
  assert.equal(isVolatilePromptVariable("{{$date}}"), false);
  assert.equal(isVolatilePromptVariable("{{$time}}"), true);
  assert.equal(isVolatilePromptVariable("{{$now}}"), true);
});

test("the variables named here are the ones the send path fills in per second", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /\$time: localTime,/);
  assert.match(adapter, /\$now: `\$\{localDate\}T\$\{localTime\}/);
});

test("the editor shows the note for the draft and marks the chips", () => {
  const dialog = readSrc(
    "features/chat/components/system-prompt-editor-dialog.tsx",
  );
  assert.match(dialog, /volatilePromptVariables\(promptDraft\)/);
  assert.match(dialog, /volatileVariables\.length > 0 \? \(/);
  assert.match(dialog, /isVolatilePromptVariable\(token\)/);
});
