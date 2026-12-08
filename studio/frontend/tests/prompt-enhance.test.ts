// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const MENU = readSrc("components/assistant-ui/prompt-enhance-menu.tsx");
const THREAD = readSrc("components/assistant-ui/thread.tsx");

test("every composer write is gated on the chat the rewrite started in", () => {
  const run = MENU.slice(
    MENU.indexOf("async function runEnhance"),
    MENU.indexOf("function keepKeys"),
  );
  assert.match(
    run,
    /const sameChat = \(\) => mainThreadId\(\) === threadAtStart;/,
  );
  // Both writers check the chat; the streaming one also yields to any other writer.
  assert.equal(run.match(/composer\.setText\(/g)?.length, 2);
  assert.equal(run.match(/sameChat\(\)/g)?.length, 2);
  assert.match(
    run,
    /if \(!ours\.has\(composer\.getState\(\)\.text\)\) \{\n\s+controller\.abort\(\);/,
  );
});

test("switching chats restores the draft before the runtime switches, then stops", () => {
  const run = MENU.slice(
    MENU.indexOf("async function runEnhance"),
    MENU.indexOf("function keepKeys"),
  );
  const sub = run.slice(run.indexOf("useChatRuntimeStore.subscribe"));
  assert.ok(sub.indexOf("write(before)") < sub.indexOf("controller.abort()"));
  assert.match(run, /finally \{\n\s+stopOnSwitch\(\);/);
});

test("sending waits for a running rewrite", () => {
  const submit = THREAD.slice(
    THREAD.indexOf("const handleSubmit = useCallback("),
  );
  const guard = submit.indexOf("usePromptEnhanceRun.getState().running");
  assert.ok(guard > 0 && guard < submit.indexOf("if (isResearchActive)"));
  assert.match(THREAD, /hasPendingAttachments \|\|\n\s+enhanceRunning;/);
});

test("dictation waits for a running rewrite", () => {
  const start = THREAD.slice(
    THREAD.indexOf("const startDictation = useCallback("),
  );
  const guard = start.indexOf("usePromptEnhanceRun.getState().running");
  assert.ok(
    guard > 0 && guard < start.indexOf("aui.composer().startDictation()"),
  );
});
