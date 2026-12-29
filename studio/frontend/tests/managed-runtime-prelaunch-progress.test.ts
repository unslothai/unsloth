// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

test("named managed prelaunch has an indeterminate verification label, before byte progress", () => {
  const runtime = readFileSync(new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url), "utf8");
  const poll = runtime.slice(runtime.indexOf("const pollLoad = async"));
  const phase = poll.indexOf('prog.phase === "preparing_runtime"');
  assert.ok(phase >= 0);
  assert.ok(phase < poll.indexOf("prog.bytes_total <= 0"));
  assert.match(poll.slice(phase, phase + 330), /showStarting\("Checking approved runtime files, device and model before launch\."\);[\s\S]*return;/);
  assert.match(runtime.slice(runtime.indexOf("const showStarting"), runtime.indexOf("let shownPrelaunchWarning")), /percent: null/);
});
