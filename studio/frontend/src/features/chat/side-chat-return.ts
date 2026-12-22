// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";
import { create } from "zustand";
import { useBrowserStore } from "@/features/browser/store";
import { useSelectionQuotes } from "./quotes/selection-quotes-store";

export const SideChatOriginContext = createContext<() => string>(() => "");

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

export function askInSideChat(text: string): void {
  useBrowserStore.getState().openSurface({ surface: "side" });
  // For the tab just shown: a chat can have several side chats, and each reads its own.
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
