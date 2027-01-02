// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { AssistantRuntimeImpl, LocalRuntimeCore } from "@assistant-ui/core/internal";
import { create } from "zustand";

import * as sideChat from "../src/features/chat/lib/side-chat.ts";
import * as history from "../src/features/chat/stores/side-chat-history.ts";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const PANEL = new URL("../src/features/chat/components/side-chat.tsx", import.meta.url);
const store = history.useSideChatHistory;
const settled = () => new Promise((resolve) => setTimeout(resolve, 0));

function photo() {
  const written = { times: 0 };
  const image = { type: "image", image: "data:image/png;base64,AAAA", toJSON: () => (written.times++, { type: "image" }) };
  return { written, attachment: { id: "a", type: "image", name: "p.png", contentType: "image/png", status: { type: "complete" }, content: [image] } };
}

function elementNamed(node: unknown, name: string): StubElement {
  const seen = [node].flat(5) as (StubElement | null)[];
  for (const element of seen) {
    if (typeof element?.type === "function" && element.type.name === name) return element;
    if (element?.props?.children) seen.push(...([element.props.children].flat(5) as StubElement[]));
  }
  throw new Error(`${name} is not rendered`);
}

const call = ({ type, props }: StubElement) => (type as (given: unknown) => unknown)(props);

/** Runs the real SideChatMemory effect against the real assistant-ui thread. */
function openSideChat(t: test.TestContext, messages: Record<string, unknown>[], run: (options: never) => unknown = async () => ({ content: [] })) {
  store.setState({ sessions: [], open: {}, ready: true });
  const adapters = {
    chatModel: { run },
    feedback: { submit() {} },
  };
  const runtime = new AssistantRuntimeImpl(new LocalRuntimeCore({ adapters } as never, undefined) as never);
  const { thread } = runtime;
  const aui = {
    thread: () => thread,
    threadListItem: () => ({ getState: () => ({ remoteId: undefined, id: "side" }) }),
    subscribe: (changed: () => void) => {
      const stops = [thread.subscribe(changed), thread.composer.subscribe(changed)];
      return () => stops.forEach((stop) => stop());
    },
  };
  const browser = create<Record<string, unknown>>(() => ({
    chat: "single:a",
    tabs: [{ id: "tab", chat: "single:a", customTitle: null }],
    updateTab() {},
    renameTab() {},
  }));
  const settings = create<Record<string, unknown>>(() => ({ incognito: false }));
  const page = new EventTarget();
  const had = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", { value: page, configurable: true });
  const cleanups: (() => void)[] = [];
  const nothing = new Proxy({}, { get: () => () => undefined });
  const context = { Provider: "Provider" };
  const { SideChatHost } = loadWithStubs<{ SideChatHost: (props: unknown) => unknown }>(PANEL, {
    react: {
      useCallback: (given: unknown) => given,
      useMemo: (make: () => unknown) => make(),
      useRef: (current: unknown) => ({ current }),
      useContext: () => null,
      useEffect: (effect: () => (() => void) | undefined) => cleanups.push(effect() ?? (() => {})),
    },
    "react/jsx-runtime": stubJsxRuntime(),
    "react-dom": nothing,
    zustand: { create: (make: never) => { const made = create(make) as unknown as { getState(): unknown }; return Object.assign((pick: (state: unknown) => unknown) => pick(made.getState()), made); } },
    "zustand/react/shallow": nothing,
    "radix-ui": nothing,
    "@assistant-ui/react": { useAui: () => aui, useAuiState: () => false },
    "@hugeicons/core-free-icons": nothing,
    "@hugeicons/react": nothing,
    "@/components/assistant-ui/composer-model-picker/context": nothing,
    "@/components/assistant-ui/thread": nothing,
    "@/components/ui/dropdown-menu": nothing,
    "@/components/ui/tooltip": nothing,
    "@/features/browser": { SurfaceTabIdContext: context, useBrowserStore: Object.assign((pick: (state: unknown) => unknown) => pick(browser.getState()), browser) },
    "@/features/browser/editor-preview-tab": nothing,
    "@/features/browser/store": { chatKeyOfThread: String, currentEntry: () => ({ kind: "surface", surface: "side" }), onChatAdopted() {}, reopenedFrom: new Map() },
    "@/features/native-intents/use-native-file-drop": nothing,
    "@/i18n": nothing,
    "@/lib/hugeicons-derived": nothing,
    "@/lib/toast": nothing,
    "../lib/time-ago": nothing,
    "../lib/side-chat": sideChat,
    "../runtime-provider": { ChatActiveContext: context, ChatRuntimeProvider: "ChatRuntimeProvider", useChatActive: () => true },
    "../quotes/selection-quotes-store": nothing,
    "../side-chat-return": { SideChatOriginContext: context, setMainChat() {}, takeSideChatQuotes: () => [], useSideChatInbox: () => false },
    "../stores/chat-runtime-store": { forgetChatPermissions() {}, shareLevelWithSideChat: () => () => {}, useChatRuntimeStore: settings },
    "../stores/side-chat-history": { ...history, useSideChatHistory: Object.assign((pick: (state: unknown) => unknown) => pick(store.getState()), store) },
    "../thread-scroll-flag": nothing,
    "../utils/chat-thread-tombstones": { onChatThreadsDeleted() {} },
    "./chat-file-icon": { CHAT_FILE_ICON_BUTTON: "" },
  });
  const instance = call(elementNamed(SideChatHost({ active: true }), "SideChatInstance"));
  call(elementNamed(instance, "SideChatMemory"));
  const close = () => cleanups.splice(0).forEach((stop) => stop());
  t.after(() => {
    close();
    if (had) Object.defineProperty(globalThis, "window", had);
    else delete (globalThis as { window?: unknown }).window;
  });
  thread.import({
    messages: messages.map((message, index) => ({
      parentId: index === 0 ? null : (messages[index - 1].id as string),
      message: { createdAt: new Date(1), metadata: { custom: {} }, ...message } as never,
    })),
  });
  const saved = () => {
    const repo = store.getState().sessions[0]?.repo as { headId: string; messages: { message: Record<string, unknown> }[] } | undefined;
    return repo && { ...repo, messages: repo.messages.map(({ message }) => message) };
  };
  return { thread, browser, settings, page, close, saved };
}

const chat = (attachment: unknown): Record<string, unknown>[] => [
  { id: "u", role: "user", content: [{ type: "text", text: "what is this?" }], attachments: [attachment] },
  {
    id: "r",
    role: "assistant",
    content: [{ type: "text", text: "a cat" }, { type: "tool-call", toolCallId: "c", toolName: "ask", args: {}, argsText: "{}" }],
    status: { type: "complete", reason: "stop" },
  },
];

test("deleting the last exchange keeps it out of the live thread and saved history", async (t) => {
  const { thread, saved } = openSideChat(t, chat(photo().attachment));
  const previous = store.getState().open.tab;
  assert.ok(previous);
  history.saveSideChat({ id: "other", chat: "single:a", title: "Other", updatedAt: 1, repo: { messages: [] } });
  history.clearSideChatMessages("tab", () => thread.import({ messages: [] }));
  assert.deepEqual(thread.getState().messages, []);
  assert.deepEqual(store.getState().sessions.map(({ id }) => id), ["other"]);
  thread.append({ role: "user", content: [{ type: "text", text: "Fresh" }], startRun: false });
  await settled();
  assert.notEqual(store.getState().open.tab, previous);
  assert.equal(saved()?.messages.length, 1);
});

test("typing in a side chat does not write out its photos again", (t) => {
  const { written, attachment } = photo();
  const { thread, saved } = openSideChat(t, chat(attachment));
  assert.equal(saved()?.messages.length, 2);
  const session = store.getState().sessions[0];
  written.times = 0;
  for (const text of ["w", "wh", "why", "why?"]) thread.composer.setText(text);
  assert.equal(thread.composer.getState().text, "why?");
  assert.equal(written.times, 0);
  assert.equal(store.getState().sessions[0], session);
});

test("every change to a side chat is still saved at once", async (t) => {
  const { thread, browser, settings, saved } = openSideChat(t, chat(photo().attachment));
  const edited = (change: Record<string, unknown>) => {
    const repo = thread.export();
    thread.import({ ...repo, messages: repo.messages.map((item) => (item.message.id === "r" ? { ...item, message: { ...item.message, ...change } as never } : item)) });
  };
  edited({ content: [{ type: "text", text: "a dog" }, ...chat(null)[1].content as []].slice(0, 3) });
  assert.equal((saved()?.messages[1].content as { text: string }[])[0].text, "a dog");
  edited({ metadata: { custom: { note: 1 } } });
  assert.deepEqual(saved()?.messages[1].metadata, { custom: { note: 1 } });
  thread.getMessageById("r").submitFeedback({ type: "positive" });
  assert.deepEqual(saved()?.messages[1].metadata, { custom: { note: 1 }, submittedFeedback: { type: "positive" } });

  thread.getMessageById("r").getMessagePartByToolCallId("c").addToolResult("yes");
  thread.composer.setText("tool results show with the next change");
  assert.ok(JSON.stringify(saved()).includes('"result":"yes"'));

  thread.append({ role: "user", content: [{ type: "text", text: "another branch" }], parentId: "r", startRun: false } as never);
  await settled();
  const branch = saved()?.headId as string;
  assert.equal(saved()?.messages.length, 3);
  thread.append({ role: "user", content: [{ type: "text", text: "a second one" }], parentId: "r", startRun: false } as never);
  await settled();
  assert.equal(saved()?.messages.length, 4);
  thread.getMessageById(saved()?.headId as string).switchToBranch({ position: "previous" });
  assert.equal(saved()?.headId, branch);

  const repo = thread.export();
  thread.import({ headId: "r", messages: repo.messages.slice(0, 2) });
  assert.deepEqual([saved()?.headId, saved()?.messages.length], ["r", 2]);

  browser.setState({ tabs: [{ id: "tab", chat: "single:a", customTitle: "Cats" }] });
  assert.equal(store.getState().sessions[0].customTitle, "Cats");
  settings.setState({ incognito: true });
  assert.equal(store.getState().sessions[0].temporary, true);
});

test("a reply is saved without its unfinished part while it runs, and whole once it ends", async (t) => {
  let finish = () => {};
  const waiting = new Promise<void>((resolve) => (finish = resolve));
  const { thread, saved } = openSideChat(t, chat(photo().attachment), async function* () {
    yield { content: [{ type: "text", text: "It" }] };
    await waiting;
    yield { content: [{ type: "text", text: "It is a cat" }] };
  });
  thread.append("again");
  await settled();
  assert.equal(thread.getState().isRunning, true);
  assert.equal(saved()?.messages.length, 3);
  finish();
  await settled();
  assert.equal(saved()?.messages.length, 4);
  assert.deepEqual(saved()?.messages[3].content, [{ type: "text", text: "It is a cat" }]);
});

test("leaving the page or closing the tab compares everything, even a message edited in place", (t) => {
  const { thread, page, close, saved } = openSideChat(t, chat(photo().attachment));
  const content = () => thread.export().messages[1].message.content as unknown as { text: string }[];
  const texts = () => store.getState().sessions.map(({ updatedAt }) => updatedAt);
  for (const leave of [() => page.dispatchEvent(new Event("pagehide")), close]) {
    store.setState(({ sessions }) => ({ sessions: sessions.map((session) => ({ ...session, updatedAt: 0 })) }));
    content()[0].text += "!";
    leave();
    assert.notDeepEqual(texts(), [0]);
  }
  assert.equal((saved()?.messages[1].content as { text: string }[])[0].text, "a cat!!");
});
