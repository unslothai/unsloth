// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ExportedMessageRepository } from "@assistant-ui/react";
import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

export type SideChatSession = {
  id: string;
  chat: string;
  title: string;
  updatedAt: number;
  repo: ExportedMessageRepository;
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

/** What reaches localStorage: not a temporary chat's side chats, nor one too large to keep. */
export function storedSideChats(state: State): Pick<State, "sessions"> {
  return {
    sessions: state.sessions.filter(
      (session) =>
        !session.temporary &&
        JSON.stringify(session.repo).length <= MAX_SAVED_CHARS,
    ),
  };
}

// Tab bindings live with the tabs, in sessionStorage: a new window restores no tabs, so a binding
// kept in localStorage would hide its side chat from Reopen for good.
const OPEN_KEY = "unsloth_side_chat_tabs";

function sessionStore(): Storage | null {
  try {
    return globalThis.sessionStorage ?? null;
  } catch {
    return null;
  }
}

function readOpen(): Record<string, string> {
  try {
    const parsed: unknown = JSON.parse(
      sessionStore()?.getItem(OPEN_KEY) ?? "{}",
    );
    return parsed && typeof parsed === "object"
      ? (parsed as Record<string, string>)
      : {};
  } catch {
    return {};
  }
}

export const useSideChatHistory = create<State>()(
  persist((): State => ({ sessions: [], open: readOpen() }), {
    name: "unsloth_side_chat_history",
    storage: createJSONStorage(() => localStorage),
    partialize: storedSideChats,
    // Only sessions come back: an older build also kept tab bindings here.
    merge: (persisted, current) => ({
      ...current,
      sessions:
        (persisted as Partial<State> | undefined)?.sessions ?? current.sessions,
    }),
  }),
);

useSideChatHistory.subscribe((state, previous) => {
  if (state.open === previous.open) return;
  try {
    sessionStore()?.setItem(OPEN_KEY, JSON.stringify(state.open));
  } catch {
    // Storage full or blocked: the binding only lasts this page.
  }
});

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

export function loadSideChatHistory(tabId: string, chat: string): ExportedMessageRepository {
  const { open, sessions } = useSideChatHistory.getState();
  const saved = sessions.find((session) => session.id === open[tabId] && session.chat === chat);
  if (saved) return saved.repo;
  // A stale binding must not let the next send replace another chat's history.
  if (open[tabId]) bindSideChatTab(tabId, null);
  return { messages: [] };
}

export function closedSideChats(state: State, chat: string): SideChatSession[] {
  const shown = new Set(Object.values(state.open));
  return state.sessions.filter(
    (session) => session.chat === chat && !shown.has(session.id),
  );
}

export function adoptSideChats(from: string, to: string): void {
  if (from === to) return;
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.map((session) =>
      session.chat === from ? { ...session, chat: to } : session,
    ),
  }));
}

export function forgetSideChats(chat: string): void {
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.filter((session) => session.chat !== chat),
  }));
}

export function sideChatTitle(
  messages: readonly { role?: unknown; content?: unknown }[],
): string {
  for (const message of messages) {
    if (message.role !== "user" || !Array.isArray(message.content)) continue;
    for (const part of message.content as {
      type?: unknown;
      text?: unknown;
    }[]) {
      if (
        part?.type === "text" &&
        typeof part.text === "string" &&
        part.text.trim()
      ) {
        const line = part.text.trim().split("\n")[0] ?? "";
        return line.length > 40 ? `${line.slice(0, 39).trimEnd()}…` : line;
      }
    }
  }
  return "";
}
