// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const MENU = readSrc("components/assistant-ui/prompt-enhance-menu.tsx");
const THREAD = readSrc("components/assistant-ui/thread.tsx");

const RUN = MENU.slice(
  MENU.indexOf("async function runEnhance"),
  MENU.indexOf("function keepKeys"),
);

test("writes go to the starting chat's own composer, whichever chat is shown", () => {
  assert.match(MENU, /threads\.getById\(threadId\)\s*\.composer/);
  assert.match(
    RUN,
    /const target = \(\): Composer \| null => own \?\? \(sameChat\(\) \? shown : null\);/,
  );
  assert.equal(RUN.match(/composer\.setText\(/g)?.length, 1);
});

test("leaving the chat restores the draft once, then stops", () => {
  const leave = RUN.slice(RUN.indexOf("const leaveChat"));
  assert.ok(
    leave.indexOf("write(before)") < leave.indexOf("controller.abort()"),
  );
  assert.match(RUN, /sameChat\(\) \? write\(text\) : leaveChat\(\)/);
  assert.match(RUN, /finally \{\n\s+stopOnSwitch\(\);/);
});

test("another writer wins: the rewrite stops without touching its text", () => {
  assert.match(
    RUN,
    /if \(!ours\.has\(composer\.getState\(\)\.text\)\) \{\n\s+settled = true;\n\s+controller\.abort\(\);/,
  );
  assert.match(RUN, /if \(!settled\) write\(before\);/);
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

test("Undo from another chat also rewrites that chat's saved draft", () => {
  const undo = RUN.slice(
    RUN.indexOf('label: translate("chatExtras.promptEnhance.undo")'),
  );
  assert.match(
    undo,
    /target\(\)\?\.setText\(before\);\n\s+if \(!sameChat\(\)\) saveDraft\?\.\(before\);/,
  );
});

test("the saved draft slot matches the composer's: query chats and shared drafts included", () => {
  assert.match(
    MENU,
    /!item\.remoteId && isQueryDraftId\(newChatNonce\) \? newChatNonce : null/,
  );
  assert.match(
    MENU,
    /item\.remoteId \?\? queryId \?\? NEW_CHAT_DRAFT_ID,\n\s+shared,/,
  );
  assert.match(
    MENU,
    /if \(shared\) publishDraft\(text, ENHANCE_DRAFT_SOURCE\);/,
  );
});

test("leaving the chat does not save over another writer's draft", () => {
  const leave = RUN.slice(RUN.indexOf("const leaveChat"));
  assert.match(leave, /write\(before\);\n\s+if \(settled\) return;/);
  assert.ok(
    leave.indexOf("if (settled) return;\n") <
      leave.indexOf("saveDraft?.(before)"),
  );
});

test("Shorten is a built-in option with its own icon and progress label", () => {
  const options = readSrc("features/chat/prompt-enhance.ts");
  const builtIns = options.slice(
    options.indexOf("BUILT_IN_ENHANCE_OPTIONS"),
    options.indexOf("PROMPT_ENHANCE_STORAGE_KEY"),
  );
  assert.deepEqual(
    [...builtIns.matchAll(/id: "(\w+)"/g)].map((m) => m[1]),
    ["improve", "rephrase", "shorten"],
  );
  assert.match(builtIns, /slightly shorter/i);
  assert.match(
    MENU,
    /shorten: \{\s*verb: "chatExtras\.promptEnhance\.builtIn\.shortening",[^}]*icon: ArrowShrink02Icon,\s*\}/,
  );
  assert.equal(enText("chatExtras.promptEnhance.builtIn.shortening"), "Shortening...");
});

test("Enhance prompt carries a New tag in the + menu", () => {
  assert.match(
    MENU,
    /\{t\("settings\.chat\.menu\.enhancePrompt"\)\}\n\s*<span className="ml-auto[^"]*text-control-accent">\s*\{t\("chatExtras\.promptEnhance\.newBadge"\)\}\s*<\/span>/,
  );
  assert.equal(enText("settings.chat.menu.enhancePrompt"), "Enhance prompt");
  assert.equal(enText("chatExtras.promptEnhance.newBadge"), "New");
});
