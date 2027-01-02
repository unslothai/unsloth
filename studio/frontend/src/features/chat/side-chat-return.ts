// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";
import { create } from "zustand";
import { threadOfChatKey } from "@/features/browser/editor-preview-tab";
import { useBrowserStore } from "@/features/browser/store";
import { useSelectionQuotes } from "./quotes/selection-quotes-store";

export const SideChatOriginContext = createContext<() => string>(() => "");

// Until its first message a new chat's key is not the id its files are stored under.
const useNewChatThreads = create<{ byChat: Record<string, string> }>(() => ({ byChat: {} }));

let newItem: string | null = null;

export function followMainThread(chat: string, itemId: string, threadId: string | null): void {
  if (!threadId) newItem = itemId;
  const keyIsThread = !threadId || threadOfChatKey(chat) === threadId;
  // The key and the thread do not change together when another chat is opened.
  if (!keyIsThread && newItem !== itemId) return;
  if (threadId) newItem = null;
  const { [chat]: _known, ...byChat } = useNewChatThreads.getState().byChat;
  useNewChatThreads.setState({ byChat: keyIsThread ? byChat : { ...byChat, [chat]: threadId } });
}

export function threadOfChat(chat: string, { byChat } = useNewChatThreads.getState()): string | null {
  return byChat[chat] ?? threadOfChatKey(chat);
}

export function useThreadOfChat(chat: string): string | null {
  return useNewChatThreads((state) => threadOfChat(chat, state));
}

type MainChat = { chat: () => string; composerKey: () => string };

let mainChat: MainChat | null = null;

export function setMainChat(next: MainChat | null): void {
  mainChat = next;
}

export function sendToMainChat(origin: string, text: string): boolean {
  const body = text.trim();
  if (!mainChat || !body || !origin || mainChat.chat() !== origin) return false;
  const key = mainChat.composerKey();
  if (!key) return false;
  useSelectionQuotes.getState().add(key, body, null);
  return true;
}

export const useSideChatInbox = create<{ byTab: Record<string, string[]> }>(() => ({ byTab: {} }));

export const useSplitView = create<{ chat: string | null }>(() => ({ chat: null }));

let giveUp: ReturnType<typeof setTimeout> | undefined;

export function endSplitView(): void {
  clearTimeout(giveUp);
  useSplitView.setState({ chat: null });
}

export function openSideBeside(): void {
  const browser = useBrowserStore.getState();
  browser.openSurface({ surface: "side" });
  browser.setFullView(false);
  browser.setFloating(false);
}

export function openSplitView(chat: string): void {
  endSplitView();
  useSplitView.setState({ chat });
  giveUp = setTimeout(() => {
    endSplitView();
    if (useBrowserStore.getState().chat === chat) openSideBeside();
  }, 10_000);
}

export function askInSideChat(text: string): void {
  useBrowserStore.getState().openSurface({ surface: "side" });
  // A chat can have several side chats, and each reads its own tab.
  const tabId = useBrowserStore.getState().activeTabId;
  const body = text.trim();
  if (!tabId || !body) return;
  useSideChatInbox.setState((state) => ({
    byTab: { ...state.byTab, [tabId]: [...(state.byTab[tabId] ?? []), body] },
  }));
}

export function takeSideChatQuotes(tabId: string): string[] {
  const waiting = useSideChatInbox.getState().byTab[tabId] ?? [];
  if (waiting.length === 0) return waiting;
  useSideChatInbox.setState((state) => {
    const { [tabId]: _taken, ...byTab } = state.byTab;
    return { byTab };
  });
  return waiting;
}
