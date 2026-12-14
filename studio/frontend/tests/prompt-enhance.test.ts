// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { enText } from "./helpers/en-text.ts";
import { enhanceMaxTokens } from "../src/features/chat/utils/enhance-max-tokens.ts";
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
    /if \(!ours\.includes\(composer\.getState\(\)\.text\)\) \{\n\s+settled = true;\n\s+controller\.abort\(\);/,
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
  assert.match(undo, /target\(\)\?\.setText\(before\);/);
  assert.match(
    undo,
    /if \(!sameChat\(\)\) \{\n\s+saveDraft\?\.\(before, used\.map\(\(paste\) => paste\.text\)\);/,
  );
});

test("the saved draft slot matches the composer's: query chats and shared drafts included", () => {
  assert.match(
    MENU,
    /!item\.remoteId && isQueryDraftId\(newChatNonce\) \? newChatNonce : null/,
  );
  assert.match(
    MENU,
    /const draftId = item\.remoteId \?\? queryId \?\? NEW_CHAT_DRAFT_ID;\n\s+const draftKey = composerDraftKey\(draftId, shared\);\n\s+const pasteDraftKey = composerPasteDraftKey\(draftId, shared\);/,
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

test("a pasted-text chip is part of the draft; other attachments are not", async () => {
  const { composerPastes, createPastedTextFile, draftWithPastes } = await import(
    "../src/features/chat/utils/pasted-text.ts"
  );
  const long = "Meeting notes. ".repeat(300);
  const second = "Second paste. ".repeat(300);
  const attachments = [
    { id: "a", file: createPastedTextFile(long) },
    { id: "b", file: new File(["figures"], "figures.txt", { type: "text/plain" }) },
    { id: "c", file: createPastedTextFile(second) },
    { id: "d" },
  ];
  const pastes = composerPastes(attachments);
  assert.deepEqual(
    pastes.map((paste) => paste.id),
    ["a", "c"],
  );
  assert.equal(
    draftWithPastes("summarise this", pastes),
    `summarise this\n\n${long}\n\n${second}`,
  );
  assert.equal(draftWithPastes("", pastes), `${long}\n\n${second}`);
  assert.equal(draftWithPastes("  typed only ", []), "  typed only ");
});

test("Enhance prompt rewrites the pasted chips with the typed text and Undo brings them back", () => {
  assert.match(
    RUN,
    /const pastes = composerPastes\(shown\.getState\(\)\.attachments\);\n\s+const draft = draftWithPastes\(before, pastes\);\n\s+if \(!draft\.trim\(\)/,
  );
  assert.match(RUN, /await enhancePrompt\(\n\s+draft,/);
  const done = RUN.slice(RUN.indexOf("stream(after);"));
  assert.match(
    done,
    /const left = settled \? \[\] : shown\.getState\(\)\.attachments;\n\s+const used = pastes\.filter\(\(paste\) =>\n\s+left\.some\(\(a\) => a\.id === paste\.id\),\n\s+\);\n\s+for \(const paste of used\) void shown\.attachment\(\{ id: paste\.id \}\)\.remove\(\);/,
  );
  const undo = RUN.slice(RUN.indexOf('label: translate("chatExtras.promptEnhance.undo")'));
  assert.match(
    undo,
    /for \(const paste of used\) void target\(\)\?\.addAttachment\(paste\.file\);/,
  );
});

test("a pasted chip alone enables Enhance prompt", () => {
  assert.match(
    THREAD,
    /const composerHasDraft = useAuiState\(\n\s+\(\{ composer \}\) =>\n\s+composer\.text\.trim\(\)\.length > 0 \|\|\n\s+composer\.attachments\.some\(\(attachment\) =>\n\s+isPastedTextFile\(\(attachment as \{ file\?: File \}\)\.file\),/,
  );
  assert.match(THREAD, /disabled=\{!modelLoaded \|\| !composerHasDraft \|\|/);
});

test("a long local draft leaves the budget to the window, not its length", () => {
  const SRC_ENHANCE = readSrc("features/chat/prompt-enhance.ts");
  assert.match(
    SRC_ENHANCE,
    /max_tokens: enhanceMaxTokens\(windowSized, base\.max_tokens, draft\.length\),/,
  );
  assert.match(SRC_ENHANCE, /windowSized: Boolean\(status\.is_gguf\)/);
  assert.match(SRC_ENHANCE, /return \{ model: picked, windowSized: false \}/);
  assert.equal(enhanceMaxTokens(true, 24, 8000), undefined);
  assert.equal(enhanceMaxTokens(true, 24, 500), 2048);
  // Text-diffusion and external models fall back to a small default when unset.
  assert.equal(enhanceMaxTokens(false, 24, 8000), 2048);
  assert.equal(enhanceMaxTokens(false, 4096, 100), 4096);
});

test("a long streamed rewrite keeps only the last few written prefixes", () => {
  assert.match(RUN, /const ours = \[before\];/);
  assert.match(RUN, /if \(ours\.length > 8\) ours\.splice\(1, 1\);/);
  assert.doesNotMatch(RUN, /new Set\(\[before\]\)/);
});
