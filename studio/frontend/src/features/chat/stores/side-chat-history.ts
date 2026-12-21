// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

/** One side chat, kept under the main chat it was asked from; never reachable from another chat. */
export type SideChatSession = {
  id: string;
  /** The main chat's key (browser store `chat`). */
  chat: string;
  title: string;
  updatedAt: number;
  /** The runtime's export, imported back to reopen it. */
  repo: unknown;
};

type State = {
  sessions: SideChatSession[];
  /** Which session each Side chat tab shows, so a reload brings the conversation back. */
  open: Record<string, string>;
};

const MAX_PER_CHAT = 10;
const MAX_SESSIONS = 200;
// A side chat with large attachments stays in memory only; one entry must not fill localStorage.
const MAX_SAVED_CHARS = 1_000_000;

export const useSideChatHistory = create<State>()(
  persist((): State => ({ sessions: [], open: {} }), {
    name: "unsloth_side_chat_history",
    storage: createJSONStorage(() => localStorage),
    partialize: (state) => ({
      open: state.open,
      sessions: state.sessions.filter((session) => JSON.stringify(session.repo).length <= MAX_SAVED_CHARS),
    }),
  }),
);

export function newSideChatId(): string {
  return `side-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

/** Saves a side chat under its main chat, newest first, keeping the newest few per chat. */
export function saveSideChat(session: SideChatSession): void {
  useSideChatHistory.setState((state) => {
    const others = state.sessions.filter((entry) => entry.id !== session.id);
    const sessions = [session, ...others];
    const perChat = new Map<string, number>();
    const kept = sessions.filter((entry) => {
      const count = (perChat.get(entry.chat) ?? 0) + 1;
      perChat.set(entry.chat, count);
      return count <= MAX_PER_CHAT;
    });
    return { sessions: kept.slice(0, MAX_SESSIONS) };
  });
}

export function bindSideChatTab(tabId: string, sessionId: string | null): void {
  useSideChatHistory.setState((state) => {
    const { [tabId]: _old, ...open } = state.open;
    return { open: sessionId ? { ...open, [tabId]: sessionId } : open };
  });
}

/** This chat's earlier side chats that no tab shows now, newest first. */
export function closedSideChats(state: State, chat: string): SideChatSession[] {
  const shown = new Set(Object.values(state.open));
  return state.sessions.filter((session) => session.chat === chat && !shown.has(session.id));
}

/** A new chat's side chats follow it to its saved id. */
export function adoptSideChats(from: string, to: string): void {
  if (from === to) return;
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.map((session) => (session.chat === from ? { ...session, chat: to } : session)),
  }));
}

/** A deleted chat's side chats go with it. */
export function forgetSideChats(chat: string): void {
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.filter((session) => session.chat !== chat),
  }));
}

/** The first question, as the Reopen button names a side chat. */
export function sideChatTitle(messages: readonly { role?: unknown; content?: unknown }[]): string {
  for (const message of messages) {
    if (message.role !== "user" || !Array.isArray(message.content)) continue;
    for (const part of message.content as { type?: unknown; text?: unknown }[]) {
      if (part?.type === "text" && typeof part.text === "string" && part.text.trim()) {
        const line = part.text.trim().split("\n")[0] ?? "";
        return line.length > 40 ? `${line.slice(0, 39).trimEnd()}…` : line;
      }
    }
  }
  return "";
}
