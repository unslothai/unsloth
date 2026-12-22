// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  type StateStorage,
  createJSONStorage,
  persist,
} from "zustand/middleware";

export type SideChatSession = {
  id: string;
  chat: string;
  title: string;
  updatedAt: number;
  repo: unknown;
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
// All of them, newest first: localStorage holds about 5M for the whole app.
const MAX_TOTAL_CHARS = 2_000_000;

export function storedSideChats(
  state: Pick<State, "sessions">,
): Pick<State, "sessions"> {
  let left = MAX_TOTAL_CHARS;
  return {
    sessions: state.sessions.filter((session) => {
      if (session.temporary) return false;
      const size = JSON.stringify(session.repo).length;
      if (size > Math.min(left, MAX_SAVED_CHARS)) return false;
      left -= size;
      return true;
    }),
  };
}

/** What another window saved or deleted, with this one's unsaved side chats kept. */
export function mergeSideChats(
  saved: readonly SideChatSession[],
  mine: SideChatSession[],
): SideChatSession[] {
  const stored = new Set(storedSideChats({ sessions: mine }).sessions);
  const unsaved = mine.filter((session) => !stored.has(session));
  const ids = new Set(unsaved.map((session) => session.id));
  return [...unsaved, ...saved.filter((session) => !ids.has(session.id))].sort(
    (a, b) => b.updatedAt - a.updatedAt,
  );
}

// Per window, like the tabs: a stale binding would hide its side chat from Reopen.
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

const HISTORY_KEY = "unsloth_side_chat_history";

const historyStorage: StateStorage = {
  getItem: (key) => localStorage.getItem(key),
  removeItem: (key) => localStorage.removeItem(key),
  setItem: (key, value) => {
    try {
      localStorage.setItem(key, value);
    } catch {
      // Storage full: these last this page, and the next save tries again.
    }
  },
};

export const useSideChatHistory = create<State>()(
  persist((): State => ({ sessions: [], open: readOpen() }), {
    name: HISTORY_KEY,
    storage: createJSONStorage(() => historyStorage),
    partialize: storedSideChats,
    merge: (persisted, current) => ({
      ...current,
      sessions: mergeSideChats(
        (persisted as Partial<State> | undefined)?.sessions ?? [],
        current.sessions,
      ),
    }),
  }),
);

// Every save writes the whole list, so a stale one would erase another window's side chats.
globalThis.addEventListener?.("storage", (event) => {
  if (event.key === HISTORY_KEY) void useSideChatHistory.persist.rehydrate();
});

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

/** The side chat a tab shows was asked while its chat was temporary. */
export function tabSideChatTemporary(tabId: string): boolean {
  const { open, sessions } = useSideChatHistory.getState();
  return sessions.some(
    (session) => session.id === open[tabId] && session.temporary === true,
  );
}

export function saveSideChat(given: SideChatSession): void {
  useSideChatHistory.setState((state) => {
    const before = state.sessions.find((entry) => entry.id === given.id);
    // For good: reopened later, it must not reach storage.
    const session = before?.temporary ? { ...given, temporary: true } : given;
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

const lastShown = new Map<string, string>();

/** Its tab is going: the side chat is free to reopen elsewhere, or here if the tab comes back. */
export function releaseSideChatTab(tabId: string): void {
  const sessionId = useSideChatHistory.getState().open[tabId];
  if (sessionId) lastShown.set(tabId, sessionId);
  else lastShown.delete(tabId);
  bindSideChatTab(tabId, null);
}

/** A reopened tab takes back the side chat it was closed on, unless another tab shows it by now. */
export function restoreSideChatTab(tabId: string, from: string | undefined): void {
  const sessionId = from && lastShown.get(from);
  const { open } = useSideChatHistory.getState();
  if (!sessionId || open[tabId] || Object.values(open).includes(sessionId))
    return;
  bindSideChatTab(tabId, sessionId);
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
