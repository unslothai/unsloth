// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { sideChatHistory } from "../src/features/chat/lib/side-chat.ts";

const read = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");
const text = (role: string, value: string) => ({ role, content: [{ type: "text", text: value }] });

test("the side chat's context is the main chat's text, newest first within its budget, starting on a user turn", () => {
  const messages = [
    text("user", "first question"),
    text("assistant", "first answer"),
    { role: "assistant", content: [{ type: "tool-call", toolName: "python", args: {} }] },
    text("user", "second question"),
    text("assistant", "second answer"),
  ];
  assert.deepEqual(sideChatHistory(messages), [
    { role: "user", content: "first question" },
    { role: "assistant", content: "first answer" },
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ]);
  assert.deepEqual(sideChatHistory(messages, "second question".length + "second answer".length + 5), [
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ]);
  assert.deepEqual(sideChatHistory(messages, "second answer".length), []);
});

test("context is the owning chat's, read once at the send, before the run awaits anything", () => {
  const panel = read("../src/features/chat/components/side-chat.tsx");
  // Only its own chat's messages: a reader for chat A gives nothing while chat B is shown.
  assert.match(panel, /useBrowserStore\.getState\(\)\.chat === chatRef\.current\s*\? sideChatHistory\(mainThreadMessages\(\)\)\s*: \[\]/);
  assert.match(panel, /const origin = useCallback\(\(\) => chatRef\.current, \[\]\);/);
  assert.match(panel, /const side = useMemo\(\s*\(\) => \(\{ context: readContext, chat: origin \}\),\s*\[readContext, origin\],?\s*\);/);
  assert.match(panel, /side=\{side\}/);
  const adapter = read("../src/features/chat/api/chat-adapter.ts");
  const run = adapter.slice(adapter.indexOf("export function createOpenAIStreamAdapter"));
  const snapshot = run.indexOf("const sideContext = options.side?.context() ?? [];");
  assert.ok(snapshot > 0 && snapshot < run.indexOf("await "), "snapshot before the first await");
  assert.match(run, /if \(sideContext\.length > 0\) outboundMessages = \[\.\.\.sideContext, \.\.\.outboundMessages\];/);
});

test("the side chat is a full chat that is never saved and never takes over the chat on screen", () => {
  const panel = read("../src/features/chat/components/side-chat.tsx");
  assert.match(panel, /<ChatRuntimeProvider\s+modelType="base"\s+detached=\{true\}\s+side=\{side\}\s+syncActiveThreadId=\{false\}\s+listThreads=\{false\}\s*>/);
  assert.match(panel, /<Thread hideWelcome=\{true\} \/>/);
  // The panel sits in the main chat's runtime, which cannot nest another: the side chat runs beside it.
  assert.match(panel, /\{slot \? createPortal\(<SideChatView active=\{active\} tabId=\{tabId\} chat=\{chat\} \/>, slot\) : null\}/);
  assert.match(read("../src/features/chat/chat-page.tsx"), /\) : null\}\s*<SideChatHost active=\{active\} \/>\s*<\/LibraryAttachmentTargetContext\.Provider>/);

  const provider = read("../src/features/chat/runtime-provider.tsx");
  assert.match(provider, /const ownsActiveChat = modelType === "base" && !pairId && !backgrounded && !detached;/);
  for (const sync of ["ThreadScopedSettingsSync", "ActiveBranchRegistrar", "ThreadContextUsageRecount"]) {
    assert.match(provider, new RegExp(`<${sync} enabled=\\{ownsActiveChat\\} />`));
  }
  // Its first save must not publish it as the active chat, which would take the header and title.
  assert.match(provider, /backgroundedRef\.current = backgrounded \|\| detached;/);
  assert.match(provider, /backgrounded=\{backgrounded \|\| detached\}/);
  assert.match(provider, /<ActiveThreadSync enabled=\{ownsActiveChat && !newThreadNonce && !initialThreadId\} \/>/);

  const thread = read("../src/components/assistant-ui/thread.tsx");
  assert.match(provider, /const incognitoAtInit =\s*detached \|\| \(claim \? claim\.incognito : runtimeStateAtInit\.incognito\);/);
  assert.match(provider, /createStudioDbAdapter\(modelType, pairId, projectId, listThreads, newThreadSwitchStateRef, detached\)/);
  // Only useShownThreadId reads the active chat; every view asks it for the chat it shows.
  assert.equal(thread.match(/useChatRuntimeStore\(\((s|state)\) => (s|state)\.activeThreadId\)/g)?.length, 1);

});

test("a side chat's tool output is filed and read under one scope apart from the main chat's", () => {
  const provider = read("../src/features/chat/runtime-provider.tsx");
  assert.match(provider, /value=\{detached \? SIDE_CHAT_TOOL_SCOPE : toolPaneScope\(modelType, pairId\)\}/);
  assert.match(provider, /\.\.\.\(detached \? \{ toolScope: SIDE_CHAT_TOOL_SCOPE \} : \{\}\)/);
  const adapter = read("../src/features/chat/api/chat-adapter.ts");
  assert.match(adapter, /options\.toolScope \?\? toolPaneScope\(options\.modelType, options\.pairId\)/);
});

test("a side chat stays active for its own controls while window chords stay with the main chat", () => {
  const panel = read("../src/features/chat/components/side-chat.tsx");
  assert.match(panel, /<ChatActiveContext\.Provider value=\{active\}>/);
  assert.match(read("../src/features/chat/chat-page.tsx"), /<SideChatHost active=\{active\} \/>/);
  const provider = read("../src/features/chat/runtime-provider.tsx");
  assert.match(provider, /return useContext\(ChatActiveContext\) && !useContext\(DetachedChatContext\);/);
  const thread = read("../src/components/assistant-ui/thread.tsx");
  // Click-driven controls keep the page's active state; only chords use the owner flag.
  assert.match(thread, /const dictationEntryDisabled = !chatActive;/);
  for (const id of ["startDictation", "attachFiles", "openComposerMenu", "stopGeneration"]) {
    assert.match(thread, new RegExp(`useShortcut\\(\\s*"${id}",[\\s\\S]*?enabled: shortcutsActive`));
  }
  assert.match(read("../src/components/assistant-ui/tool-confirmation-controls.tsx"), /const chatActive = useChatShortcutsActive\(\);/);
  assert.match(read("../src/components/assistant-ui/voice-shortcuts.tsx"), /const active = useChatShortcutsActive\(\);/);
});

test("a side chat survives its chat being saved: keyed by its tab, with a context reader that never changes", () => {
  const panel = read("../src/features/chat/components/side-chat.tsx");
  assert.match(panel, /<SideChatInstance key=\{tabId\} tabId=\{tabId\} chat=\{chat\} active=\{active\} \/>/);
  assert.match(panel, /chatRef\.current = chat;/);
  assert.match(panel, /useBrowserStore\.getState\(\)\.chat === chatRef\.current/);
});

test("a side chat's browser actions open in the panel of the chat it sits beside", () => {
  const adapter = read("../src/features/chat/api/chat-adapter.ts");
  assert.match(adapter, /: options\.side\s*\? options\.side\.chat\(\)/);
});

test("a side chat beside a saved chat is temporary for drafts and files too", () => {
  const thread = read("../src/components/assistant-ui/thread.tsx");
  // Drafts: never written to storage or shared with the main composer.
  assert.match(thread, /const detached = useInDetachedChat\(\);\s*const incognito = useChatRuntimeStore\(\(s\) => s\.incognito\) \|\| detached;/);
  const provider = read("../src/features/chat/runtime-provider.tsx");
  // Files: originals are not uploaded to keep, and tool-only files are refused as in a temporary chat.
  assert.match(provider, /const incognito = this\.alwaysTemporary \|\| useChatRuntimeStore\.getState\(\)\.incognito;/);
  assert.match(provider, /new ToolOnlyAttachmentAdapter\(detached\)/);
  assert.match(provider, /useChatRuntimeStore\.getState\(\)\.activeThreadId,\s*\);\s*\},\s*detached,\s*\),/);
  assert.match(provider, /newThreadSwitchStateRef,\s*detached,\s*\);\s*const persistedChatAdapter/);
});

test("closing and reopening the panel keeps a side chat's unsent text", () => {
  const thread = read("../src/components/assistant-ui/thread.tsx");
  // The runtime and its composer outlive the view; restoring the empty temporary draft would wipe them.
  assert.match(thread, /if \(draftScope === INCOGNITO_DRAFT_SCOPE\) \{[^}]*?if \(!detached\) composer\.setText\(temporaryQueryDraft\(draftKey\)\);\s*return;/);
});

test("a side chat offers no deep research, which needs a saved thread", () => {
  const adapter = read("../src/features/chat/api/chat-adapter.ts");
  assert.match(adapter, /let deepResearchArmed =\s*runtime\.deepResearchEnabled &&\s*!options\.pairId &&\s*!options\.side &&/);
  const thread = read("../src/components/assistant-ui/thread.tsx");
  assert.match(thread, /const inSideChat = useInDetachedChat\(\);\s*const researchOff = researchUsed \|\| inSideChat;\s*const effectiveDeepResearchEnabled = deepResearchEnabled && !researchOff;/);
  assert.match(thread, /researchAvailable=\{!researchOff\}/);
  // The used-research effect still keys on the shown chat, so a side chat never switches the main one's research off.
  assert.match(thread, /if \(!researchUsed\) return;/);
});

test("a side chat in Compare gets no context from the single chat hidden behind it", () => {
  const side = read("../src/features/chat/components/side-chat.tsx");
  assert.match(side, /const shown = useChatActive\(\);\s*useEffect\(\(\) => \{\s*if \(!shown\) return;\s*mainThreadMessages = \(\) =>/);
  assert.match(side, /\}, \[aui, shown\]\);/);
  // The bridge sits under the base runtime's ChatActiveContext, which is false while Compare is shown.
  const page = read("../src/features/chat/chat-page.tsx");
  assert.match(page, /<ChatActiveContext\.Provider value=\{active && !baseBackgrounded\}>/);
  assert.match(page, /<WorkspaceBridges \/>/);
});

test("a duplicated Side chat tab gets its own slot, so each tab shows its own side chat", () => {
  const side = read("../src/features/chat/components/side-chat.tsx");
  assert.match(side, /const tabId = useContext\(SurfaceTabIdContext\);/);
  assert.match(side, /slots: element \? \{ \.\.\.slots, \[tabId\]: element \} : slots/);
  assert.match(side, /const slot = useSideChatSlots\(\(state\) => state\.slots\[tabId\]\);/);
  assert.match(side, /<SideChatInstance key=\{tabId\} tabId=\{tabId\} chat=\{chat\} active=\{active\} \/>/);
  assert.match(
    read("../src/features/browser/tab-view.tsx"),
    /<SurfaceTabIdContext\.Provider value=\{tab\.id\}>\s*<SurfaceTabView entry=\{entry\} active=\{active\} \/>/,
  );
});

test("To-dos and Activity show nothing from the single chat hidden behind Compare", () => {
  const plan = read("../src/features/chat/components/task-list.tsx");
  assert.match(plan, /const shown = useChatActive\(\);\s*useEffect\(\(\) => \{\s*useTaskListStore\.setState\(\{\s*items: shown \? \(JSON\.parse\(serialized\) as TaskItem\[\] \| null\) : null,\s*\}\);\s*\}, \[serialized, shown\]\);/);
  const activity = read("../src/features/chat/components/activity.tsx");
  assert.match(activity, /const shown = useChatActive\(\);\s*useEffect\(\(\) => \{\s*useToolActivityStore\.setState\(\{\s*items: shown \? \(JSON\.parse\(serialized\) as ToolActivity\[\]\) : \[\],\s*\}\);\s*\}, \[serialized, shown\]\);/);
});

test("Ctrl+Tab in a side chat cycles the panel's tabs, not the main chat", () => {
  const panel = read("../src/features/browser/browser-panel.tsx");
  // The side chat's React events bubble through the chat page, so the chord is caught on the DOM.
  assert.match(panel, /section\.addEventListener\("keydown", cycle\);/);
  assert.match(panel, /if \(!event\.ctrlKey \|\| event\.metaKey \|\| event\.altKey \|\| event\.key !== "Tab"\) return;[\s\S]*?event\.preventDefault\(\);/);
  assert.doesNotMatch(panel, /onKeyDown=\{\(event\) => \{[\s\S]{0,600}event\.key === "Tab" && tabs\.length > 1/);
});

test("duplicated Side chat tabs each report running, so one going idle or closing leaves the other's dot", () => {
  const side = read("../src/features/chat/components/side-chat.tsx");
  assert.match(side, /running: \{ \.\.\.state\.running, \[tabId\]: \{ chat, running \} \}/);
  assert.match(side, /const \{ \[tabId\]: _gone, \.\.\.running \} = state\.running;/);
  assert.match(side, /Object\.values\(state\.running\)\.some\(\(entry\) => entry\.chat === chat && entry\.running\)/);
  assert.match(side, /<SideChatLink tabId=\{tabId\} chat=\{chat\} \/>/);
});

test("a desktop file dropped on a side chat attaches to the side chat, not the main chat's draft", () => {
  const panel = readFileSync(new URL("../src/features/chat/components/side-chat.tsx", import.meta.url), "utf8");
  // Tauri drops are window-wide; only a registered target keeps the chat-wide handler off it.
  assert.match(panel, /const \{ ref: nativeDrop \} = useNativeFileDrop\(\{\s*onFiles: async \(files\) => \{\s*await Promise\.all\(files\.map\(\(file\) => aui\.composer\(\)\.addAttachment\(file\)\)\);/);
  assert.match(panel, /nativeDrop\(element\);/);
});
