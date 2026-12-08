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
  assert.match(run, /if \(sameChat\(\)\) composer\.setText\(text\);/);
  // Only the gated writer touches the composer.
  assert.equal(run.match(/composer\.setText\(/g)?.length, 1);
  assert.match(
    run,
    /action: \{ label: "Undo", onClick: \(\) => write\(before\) \}/,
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
