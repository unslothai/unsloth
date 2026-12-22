// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { readSrc } from "./helpers/kit.ts";

const PANEL = readSrc("features/chat/components/side-chat.tsx");
const PROVIDER = readSrc("features/chat/runtime-provider.tsx");
const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const THREAD = readSrc("components/assistant-ui/thread.tsx");

test("context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const say = (role: string, content: string) => ({ role, content });
  const second = [say("user", "second question"), say("assistant", "second answer")];
  const all = [say("user", "first question"), say("assistant", "first answer"), ...second];
  const messages: unknown[] = all.map(({ role, content }) => ({ role, content: [{ type: "text", text: content }] }));
  messages.splice(2, 0, { role: "assistant", content: [{ type: "tool-call", toolName: "python", args: {} }] });
  const history = (budget?: number) => sideChatHistory(messages as Parameters<typeof sideChatHistory>[0], budget);
  assert.deepEqual(history(), all);
  assert.deepEqual(history("second question".length + "second answer".length + 5), second);
  assert.deepEqual(history("second answer".length), []);
});

test("context comes only from the owning chat, read once before the run awaits anything", () => {
  assert.match(PANEL, /useBrowserStore\.getState\(\)\.chat === chatRef\.current\s*\? sideChatHistory\(mainThreadMessages\(\)\)\s*: \[\]/);
  const run = ADAPTER.slice(ADAPTER.indexOf("export function createOpenAIStreamAdapter"));
  const snapshot = run.indexOf("const sideContext = options.side?.context() ?? [];");
  assert.ok(snapshot > 0 && snapshot < run.indexOf("await "));
});

test("the side chat is never saved, never takes over the chat on screen and scopes its tools apart", () => {
  assert.match(PANEL, /<ChatRuntimeProvider\s+modelType="base"\s+detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}\s*>/);
  for (const pattern of [
    /const ownsActiveChat = modelType === "base" && !pairId && !backgrounded && !detached;/,
    /const incognitoAtInit =\s*detached \|\|/,
    /const incognito = this\.alwaysTemporary \|\|/,
    /new ToolOnlyAttachmentAdapter\(detached\)/,
    /value=\{detached \? SIDE_CHAT_TOOL_SCOPE : toolPaneScope\(modelType, pairId\)\}/,
  ])
    assert.match(PROVIDER, pattern);
  // Only useShownThreadId reads the active chat.
  assert.equal(THREAD.match(/useChatRuntimeStore\(\((s|state)\) => (s|state)\.activeThreadId\)/g)?.length, 1);
  // Restoring the empty temporary draft would wipe unsent text.
  assert.match(THREAD, /if \(!detached\) composer\.setText\(temporaryQueryDraft\(draftKey\)\);/);
  // Deep research needs a saved thread.
  assert.match(ADAPTER, /let deepResearchArmed =\s*runtime\.deepResearchEnabled &&\s*!options\.pairId &&\s*!options\.side &&/);
});

test("a chord acts only on the chat in use", () => {
  for (const id of ["startDictation", "attachFiles", "openComposerMenu", "stopGeneration"])
    assert.match(THREAD, new RegExp(`useShortcut\\(\\s*"${id}",[\\s\\S]*?enabled: chatActive[\\s\\S]*?claims:[^}]*claimsShortcut`));
  assert.match(readSrc("components/assistant-ui/tool-confirmation-controls.tsx"), /const claimsShortcut = useChatShortcutClaims\(cardRef\);/);
});

test("Side chat, To-dos and Activity read nothing from the single chat hidden behind Compare", () => {
  assert.match(readSrc("features/chat/chat-page.tsx"), /<ChatActiveContext\.Provider value=\{active && !baseBackgrounded\}>/);
  assert.match(PANEL, /if \(!shown\) return;\s*mainThreadMessages = \(\) =>/);
  assert.match(readSrc("features/chat/components/task-list.tsx"), /items: shown \? /);
  assert.match(readSrc("features/chat/components/activity.tsx"), /const items = shown \? /);
});

test("a desktop file dropped on a side chat attaches to the side chat", () => {
  assert.match(PANEL, /useNativeFileDrop\(\{\s*onFiles: async \(files\) => \{\s*await Promise\.all\(files\.map\(\(file\) => aui\.composer\(\)\.addAttachment\(file\)\)\);/);
});

test("deleting a chat takes its side chats along even when none is open", () => {
  const source = readSrc("features/chat/components/side-chat.tsx");
  assert.match(source.slice(source.indexOf("export function MainThreadBridge")), /^[^}]*useEffect\(followMainChats, \[\]\);/);
});
