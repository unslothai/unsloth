// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sideChatHistory } from "../src/features/chat/lib/side-chat.ts";
import { readSrc } from "./helpers/kit.ts";

const text = (role: string, value: string) => ({
  role,
  content: [{ type: "text", text: value }],
});
const PANEL = readSrc("features/chat/components/side-chat.tsx");
const PROVIDER = readSrc("features/chat/runtime-provider.tsx");
const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const THREAD = readSrc("components/assistant-ui/thread.tsx");
const PAGE = readSrc("features/chat/chat-page.tsx");

test("context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const messages = [
    text("user", "first question"),
    text("assistant", "first answer"),
    {
      role: "assistant",
      content: [{ type: "tool-call", toolName: "python", args: {} }],
    },
    text("user", "second question"),
    text("assistant", "second answer"),
  ];
  const second = [
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ];
  assert.deepEqual(sideChatHistory(messages), [
    { role: "user", content: "first question" },
    { role: "assistant", content: "first answer" },
    ...second,
  ]);
  assert.deepEqual(sideChatHistory(messages, "second question".length + "second answer".length + 5), second);
  assert.deepEqual(sideChatHistory(messages, "second answer".length), []);
});

test("context is the owning chat's, read once at the send, before the run awaits anything", () => {
  // A reader for chat A gives nothing while chat B is shown; the reader survives the chat being saved.
  assert.match(PANEL, /useBrowserStore\.getState\(\)\.chat === chatRef\.current\s*\? sideChatHistory\(mainThreadMessages\(\)\)\s*: \[\]/);
  assert.match(PANEL, /chatRef\.current = chat;/);
  assert.match(PANEL, /const origin = useCallback\(\(\) => chatRef\.current, \[\]\);/);
  assert.match(PANEL, /const side = useMemo\(\s*\(\) => \(\{ context: readContext, chat: origin \}\),\s*\[readContext, origin\],?\s*\);/);
  assert.match(PANEL, /side=\{side\}/);
  const run = ADAPTER.slice(ADAPTER.indexOf("export function createOpenAIStreamAdapter"));
  const snapshot = run.indexOf("const sideContext = options.side?.context() ?? [];");
  assert.ok(snapshot > 0 && snapshot < run.indexOf("await "), "snapshot before the first await");
  assert.match(run, /if \(sideContext\.length > 0\) outboundMessages = \[\.\.\.sideContext, \.\.\.outboundMessages\];/);
});

test("the side chat is a full chat that is never saved and never takes over the chat on screen", () => {
  assert.match(
    PANEL,
    /<ChatRuntimeProvider\s+modelType="base"\s+detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}\s*>/,
  );
  assert.match(PANEL, /<Thread hideWelcome=\{true\} \/>/);
  // The main chat's runtime cannot nest another, so the side chat is portaled beside it.
  assert.match(PANEL, /\{slot \? createPortal\(<SideChatView active=\{active\} tabId=\{tabId\} chat=\{chat\} \/>, slot\) : null\}/);
  assert.match(PAGE, /\) : null\}\s*<SideChatHost active=\{active\} \/>\s*<\/LibraryAttachmentTargetContext\.Provider>/);
  assert.match(PROVIDER, /const ownsActiveChat = modelType === "base" && !pairId && !backgrounded && !detached;/);
  for (const sync of ["ThreadScopedSettingsSync", "ActiveBranchRegistrar", "ThreadContextUsageRecount"]) {
    assert.match(PROVIDER, new RegExp(`<${sync} enabled=\\{ownsActiveChat\\} />`));
  }
  assert.match(PROVIDER, /backgroundedRef\.current = backgrounded \|\| detached;/);
  assert.match(PROVIDER, /backgrounded=\{backgrounded \|\| detached\}/);
  assert.match(PROVIDER, /<ActiveThreadSync enabled=\{ownsActiveChat && !newThreadNonce && !initialThreadId\} \/>/);
  assert.match(PROVIDER, /const incognitoAtInit =\s*detached \|\| \(claim \? claim\.incognito : runtimeStateAtInit\.incognito\);/);
  assert.match(PROVIDER, /createStudioDbAdapter\(modelType, pairId, projectId, listThreads, newThreadSwitchStateRef, detached\)/);
  // Only useShownThreadId reads the active chat.
  assert.equal(THREAD.match(/useChatRuntimeStore\(\((s|state)\) => (s|state)\.activeThreadId\)/g)?.length, 1);
});

test("tool output is scoped apart from the main chat's, and browser actions open in its panel", () => {
  assert.match(PROVIDER, /value=\{detached \? SIDE_CHAT_TOOL_SCOPE : toolPaneScope\(modelType, pairId\)\}/);
  assert.match(PROVIDER, /\.\.\.\(detached \? \{ toolScope: SIDE_CHAT_TOOL_SCOPE \} : \{\}\)/);
  assert.match(ADAPTER, /options\.toolScope \?\? toolPaneScope\(options\.modelType, options\.pairId\)/);
  assert.match(ADAPTER, /: options\.side\s*\? options\.side\.chat\(\)/);
});

test("a chord acts on the chat in use: the side chat while it has focus, the main chat otherwise", () => {
  assert.match(PANEL, /<ChatActiveContext\.Provider value=\{active\}>/);
  assert.match(THREAD, /const dictationEntryDisabled = !chatActive;/);
  for (const id of ["startDictation", "attachFiles", "openComposerMenu", "stopGeneration"]) {
    assert.match(THREAD, new RegExp(`useShortcut\\(\\s*"${id}",[\\s\\S]*?enabled: chatActive[\\s\\S]*?claims:[^}]*claimsShortcut`));
  }
  const claims = readSrc("features/chat/side-chat-focus.ts");
  assert.match(claims, /if \(!detached\) return side === null;\s*return side !== null && within\.current\?\.closest\(SIDE_CHAT\) === side;/);
  // A request is answered only from the chat that shows it.
  assert.match(readSrc("components/assistant-ui/tool-confirmation-controls.tsx"), /const claimsShortcut = useChatShortcutClaims\(cardRef\);/);
  assert.match(readSrc("components/assistant-ui/voice-shortcuts.tsx"), /const active = useChatShortcutsActive\(\);/);
});

test("drafts and files are temporary, and unsent text survives closing the panel", () => {
  assert.match(THREAD, /const detached = useInDetachedChat\(\);\s*const incognito = useChatRuntimeStore\(\(s\) => s\.incognito\) \|\| detached;/);
  assert.match(PROVIDER, /const incognito = this\.alwaysTemporary \|\| useChatRuntimeStore\.getState\(\)\.incognito;/);
  assert.match(PROVIDER, /new ToolOnlyAttachmentAdapter\(detached\)/);
  assert.match(PROVIDER, /useChatRuntimeStore\.getState\(\)\.activeThreadId,\s*\);\s*\},\s*detached,\s*\),/);
  assert.match(PROVIDER, /newThreadSwitchStateRef,\s*detached,\s*\);\s*const persistedChatAdapter/);
  // The runtime outlives the view; restoring the empty temporary draft would wipe its text.
  assert.match(
    THREAD,
    /if \(draftScope === INCOGNITO_DRAFT_SCOPE\) \{[^}]*?if \(!detached\) composer\.setText\(temporaryQueryDraft\(draftKey\)\);\s*return;/,
  );
});

test("a side chat offers no deep research, which needs a saved thread", () => {
  assert.match(ADAPTER, /let deepResearchArmed =\s*runtime\.deepResearchEnabled &&\s*!options\.pairId &&\s*!options\.side &&/);
  assert.match(
    THREAD,
    /const inSideChat = useInDetachedChat\(\);\s*const researchOff = researchUsed \|\| inSideChat;\s*const effectiveDeepResearchEnabled = deepResearchEnabled && !researchOff;/,
  );
  assert.match(THREAD, /researchAvailable=\{!researchOff\}/);
  assert.match(THREAD, /if \(!researchUsed\) return;/);
});

test("Side chat, To-dos and Activity read nothing from the single chat hidden behind Compare", () => {
  assert.match(PANEL, /const shown = useChatActive\(\);\s*useEffect\(\(\) => \{\s*if \(!shown\) return;\s*mainThreadMessages = \(\) =>/);
  assert.match(PANEL, /\}, \[aui, shown\]\);/);
  assert.match(PAGE, /<ChatActiveContext\.Provider value=\{active && !baseBackgrounded\}>/);
  assert.match(PAGE, /<WorkspaceBridges \/>/);
  assert.match(
    readSrc("features/chat/components/task-list.tsx"),
    /const shown = useChatActive\(\);\s*useEffect\(\(\) => \{\s*useTaskListStore\.setState\(\{\s*items: shown \? \(JSON\.parse\(serialized\) as TaskItem\[\] \| null\) : null,\s*\}\);\s*\}, \[serialized, shown\]\);/,
  );
  assert.match(
    readSrc("features/chat/components/activity.tsx"),
    /const shown = useChatActive\(\);\s*useEffect\(\(\) => \{\s*const items = shown \? \(JSON\.parse\(serialized\) as ToolActivity\[\]\) : \[\];[\s\S]*?useToolActivityStore\.setState\(\{ items \}\);\s*\}, \[serialized, shown\]\);/,
  );
});

test("duplicated Side chat tabs each get their own slot and running state", () => {
  assert.match(PANEL, /const tabId = useContext\(SurfaceTabIdContext\);/);
  assert.match(PANEL, /slots: element \? \{ \.\.\.slots, \[tabId\]: element \} : slots/);
  assert.match(PANEL, /const slot = useSideChatSlots\(\(state\) => state\.slots\[tabId\]\);/);
  assert.match(PANEL, /<SideChatInstance key=\{tabId\} tabId=\{tabId\} chat=\{chat\} active=\{active\} \/>/);
  assert.match(
    readSrc("features/browser/tab-view.tsx"),
    /<SurfaceTabIdContext\.Provider value=\{tab\.id\}>\s*<SurfaceTabView entry=\{entry\} active=\{active\} \/>/,
  );
  assert.match(PANEL, /running: \{ \.\.\.state\.running, \[tabId\]: \{ chat, running \} \}/);
  assert.match(PANEL, /const \{ \[tabId\]: _gone, \.\.\.running \} = state\.running;/);
  assert.match(PANEL, /Object\.values\(state\.running\)\.some\(\(entry\) => entry\.chat === chat && entry\.running\)/);
  assert.match(PANEL, /<SideChatLink tabId=\{tabId\} chat=\{chat\} \/>/);
});

test("Ctrl+Tab in a side chat cycles the panel's tabs, not the main chat", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  // React events bubble through the chat page, so the chord is caught on the DOM.
  assert.match(panel, /section\.addEventListener\("keydown", cycle\);/);
  assert.match(
    panel,
    /if \(!event\.ctrlKey \|\| event\.metaKey \|\| event\.altKey \|\| event\.key !== "Tab"\) return;[\s\S]*?event\.preventDefault\(\);/,
  );
  assert.doesNotMatch(panel, /onKeyDown=\{\(event\) => \{[\s\S]{0,600}event\.key === "Tab" && tabs\.length > 1/);
});

test("a desktop file dropped on a side chat attaches to the side chat", () => {
  // Tauri drops are window-wide; only a registered target keeps the chat-wide handler off it.
  assert.match(
    PANEL,
    /const \{ ref: nativeDrop \} = useNativeFileDrop\(\{\s*onFiles: async \(files\) => \{\s*await Promise\.all\(files\.map\(\(file\) => aui\.composer\(\)\.addAttachment\(file\)\)\);/,
  );
  assert.match(PANEL, /nativeDrop\(element\);/);
});
