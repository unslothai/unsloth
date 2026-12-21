// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

export type SideChatSession = {
  id: string;
  chat: string;
  title: string;
  updatedAt: number;
  repo: unknown;
  /** From a temporary chat: in memory only. */
  temporary?: boolean;
};

type State = {
  sessions: SideChatSession[];
  open: Record<string, string>;
};

const MAX_PER_CHAT = 10;
const MAX_SESSIONS = 200;
// A side chat with large attachments stays in memory only; one entry must not fill localStorage.
const MAX_SAVED_CHARS = 1_000_000;

/** What reaches storage: not a temporary chat's side chats, nor one too large to keep. */
export function storedSideChats(state: State): State {
  const sessions = state.sessions.filter(
    (session) => !session.temporary && JSON.stringify(session.repo).length <= MAX_SAVED_CHARS,
  );
  const kept = new Set(sessions.map((session) => session.id));
  return { open: Object.fromEntries(Object.entries(state.open).filter(([, id]) => kept.has(id))), sessions };
}

export const useSideChatHistory = create<State>()(
  persist((): State => ({ sessions: [], open: {} }), {
    name: "unsloth_side_chat_history",
    storage: createJSONStorage(() => localStorage),
    partialize: storedSideChats,
  }),
);

export function newSideChatId(): string {
  return `side-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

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

export function closedSideChats(state: State, chat: string): SideChatSession[] {
  const shown = new Set(Object.values(state.open));
  return state.sessions.filter((session) => session.chat === chat && !shown.has(session.id));
}

export function adoptSideChats(from: string, to: string): void {
  if (from === to) return;
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.map((session) => (session.chat === from ? { ...session, chat: to } : session)),
  }));
}

export function forgetSideChats(chat: string): void {
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.filter((session) => session.chat !== chat),
  }));
}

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
