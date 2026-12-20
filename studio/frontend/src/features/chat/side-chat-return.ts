// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";
import { create } from "zustand";
import { useSelectionQuotes } from "./quotes/selection-quotes-store";

export const SideChatOriginContext = createContext<() => string>(() => "");

type MainChat = { chat: () => string; composerKey: () => string };

let mainChat: MainChat | null = null;

export function setMainChat(next: MainChat | null): void {
  mainChat = next;
}

/** False when the side chat's own chat is no longer shown: a reply never lands in another chat. */
export function sendToMainChat(origin: string, text: string): boolean {
  const body = text.trim();
  if (!mainChat || !body || !origin || mainChat.chat() !== origin) return false;
  const key = mainChat.composerKey();
  if (!key) return false;
  useSelectionQuotes.getState().add(key, body, null);
  return true;
}

/** Selections waiting for a chat's side chat, by browser store `chat`; its side chat takes them. */
export const useSideChatInbox = create<{ byChat: Record<string, string[]> }>(() => ({ byChat: {} }));

export function queueSideChatQuote(chat: string, text: string): void {
  const body = text.trim();
  if (!chat || !body) return;
  useSideChatInbox.setState((state) => ({
    byChat: { ...state.byChat, [chat]: [...(state.byChat[chat] ?? []), body] },
  }));
}

/** Takes the chat's waiting selections once, so a duplicated side chat tab does not quote them twice. */
export function takeSideChatQuotes(chat: string): string[] {
  const waiting = useSideChatInbox.getState().byChat[chat] ?? [];
  if (waiting.length === 0) return waiting;
  useSideChatInbox.setState((state) => {
    const { [chat]: _taken, ...byChat } = state.byChat;
    return { byChat };
  });
  return waiting;
}
