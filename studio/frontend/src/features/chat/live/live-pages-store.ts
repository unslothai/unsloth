// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The saved rows of the pages in replies, chat by chat. Apart from the page manager, so a chat can
// read them before its first picture while the manager loads later.

import type { LivePageChanges, LivePageRow, LivePageSaveFailure } from "../api/live-pages-api";

export type LivePageId = { chatId: string; messageId: string; pageKey: string };
export type LivePageSaveAnswer = LivePageRow | LivePageSaveFailure;

export interface LivePagesStoreDeps {
  /** Runs once, before the first read. May `hold` chats. */
  prepare: () => Promise<void>;
  /** Null counts as no answer. */
  read: (chatId: string, signal: AbortSignal) => Promise<LivePageRow[] | null>;
  save: (
    chatId: string,
    messageId: string,
    pageKey: string,
    changes: LivePageChanges,
    options: { signal?: AbortSignal; keepalive?: boolean },
  ) => Promise<LivePageSaveAnswer>;
  /** Temporary and side chats are never saved, so their pages live only here. */
  isLocal: (chatId: string) => boolean;
  setTimeout: (run: () => void, ms: number) => number;
  clearTimeout: (timer: number) => void;
}

/** Pages start one at a time, so one request without an end would hold up all the others. */
const ANSWER_LIMIT_MS = 5000;

type Chat = {
  rows: Map<string, LivePageRow>;
  read: boolean;
  reading: Promise<boolean> | null;
  /** What changed while the rows are read. It is newer than the answer. */
  meanwhile: [LivePageId, LivePageChanges][];
};
type Waiting = {
  changes: LivePageChanges;
  answer: Promise<LivePageSaveAnswer>;
  settle: (answer: LivePageSaveAnswer) => void;
};
type Saving = { id: LivePageId; done: Promise<LivePageSaveAnswer>; next: Waiting | null };

const rowKey = ({ messageId, pageKey }: Pick<LivePageId, "messageId" | "pageKey">) => `${messageId} ${pageKey}`;

export function createLivePagesStore({ prepare, read, save, isLocal, setTimeout, clearTimeout }: LivePagesStoreDeps) {
  const chats = new Map<string, Chat>();
  const saves = new Map<string, Saving>();
  const held = new Set<string>();
  let allHeld = false;
  let prepared: Promise<void> | null = null;

  const chatOf = (chatId: string): Chat => {
    let chat = chats.get(chatId);
    if (!chat) {
      chat = { rows: new Map(), read: false, reading: null, meanwhile: [] };
      chats.set(chatId, chat);
    }
    return chat;
  };

  const change = (id: LivePageId, changes: LivePageChanges): LivePageRow => {
    const { rows } = chatOf(id.chatId);
    const row = {
      messageId: id.messageId,
      pageKey: id.pageKey,
      startMark: false,
      height: null,
      data: null,
      ...rows.get(rowKey(id)),
      ...changes,
    };
    rows.set(rowKey(id), row);
    return row;
  };

  /** Without an answer in time a request counts as failed. */
  const limited = async <T, F>(request: (signal: AbortSignal) => Promise<T>, failed: F): Promise<T | F> => {
    const stop = new AbortController();
    let timer = 0;
    const late = new Promise<F>((resolve) => {
      timer = setTimeout(() => {
        resolve(failed);
        stop.abort();
      }, ANSWER_LIMIT_MS);
    });
    try {
      return await Promise.race([request(stop.signal).catch(() => failed), late]);
    } finally {
      clearTimeout(timer);
    }
  };

  const savesOf = (chatId: string): Saving[] => [...saves.values()].filter(({ id }) => id.chatId === chatId);

  const readRows = async (chatId: string, chat: Chat): Promise<boolean> => {
    prepared ??= prepare();
    await prepared;
    // Leaving a chat and coming straight back would read the old rows otherwise.
    for (let open = savesOf(chatId); open.length > 0; open = savesOf(chatId)) {
      await Promise.all(open.map(({ done }) => done));
    }
    chat.meanwhile = [];
    const rows = await limited((signal) => read(chatId, signal), null);
    chat.read = rows !== null;
    if (rows) {
      chat.rows = new Map(rows.map((row) => [rowKey(row), row]));
      for (const [id, changes] of chat.meanwhile) change(id, changes);
    }
    return chat.read;
  };

  /** One save per page at a time. What comes meanwhile goes together in the next one. */
  const send = (key: string, id: LivePageId, changes: LivePageChanges): Promise<LivePageSaveAnswer> => {
    const { chatId, messageId, pageKey } = id;
    const request = (signal: AbortSignal) => save(chatId, messageId, pageKey, changes, { signal });
    const saving: Saving = {
      id,
      next: null,
      done: limited(request, "noAnswer" as const).then((answer) => {
        const { next } = saving;
        saves.delete(key);
        if (typeof answer !== "string") change(id, { ...answer, ...next?.changes });
        if (next) void send(key, id, next.changes).then(next.settle);
        return answer;
      }),
    };
    saves.set(key, saving);
    return saving.done;
  };

  const store = {
    isLocal,

    /** Reads the rows of a chat, again if they are here. False if there is no answer. */
    read(chatId: string): Promise<boolean> {
      if (isLocal(chatId)) return Promise.resolve(true);
      const chat = chatOf(chatId);
      chat.reading ??= readRows(chatId, chat).finally(() => {
        chat.reading = null;
      });
      return chat.reading;
    },

    /** Whether the rows are here. The ones from before may be old while they are read again. */
    isRead(chatId: string): boolean {
      const chat = chats.get(chatId);
      return isLocal(chatId) || Boolean(chat?.read && !chat.reading);
    },

    row(id: LivePageId): LivePageRow | undefined {
      return chats.get(id.chatId)?.rows.get(rowKey(id));
    },

    save(id: LivePageId, changes: LivePageChanges, closing = false): Promise<LivePageSaveAnswer> {
      const { chatId, messageId, pageKey } = id;
      const row = change(id, changes);
      if (isLocal(chatId)) return Promise.resolve(row);
      const chat = chatOf(chatId);
      if (chat.reading) chat.meanwhile.push([id, changes]);

      const key = `${chatId} ${rowKey(id)}`;
      const running = saves.get(key);
      if (closing) {
        // The window is gone before an answer comes, so this one doesn't wait for the save on its way.
        const next = running?.next;
        if (running) running.next = null;
        const sent = save(chatId, messageId, pageKey, { ...next?.changes, ...changes }, { keepalive: true });
        if (next) void sent.then(next.settle);
        return sent;
      }
      if (!running) return send(key, id, changes);
      if (!running.next) {
        let settle: Waiting["settle"] = () => undefined;
        const answer = new Promise<LivePageSaveAnswer>((resolve) => {
          settle = resolve;
        });
        running.next = { changes: {}, answer, settle };
      }
      Object.assign(running.next.changes, changes);
      return running.next.answer;
    },

    /** The window closes: what still waits for another save goes out now. */
    flush(): void {
      for (const { id, next } of [...saves.values()]) if (next) void store.save(id, {}, true);
    },

    /** A temporary chat was saved, and now its pages are too. */
    keep(chatId: string): void {
      const chat = chatOf(chatId);
      chat.read = true;
      for (const { messageId, pageKey, startMark, height, data } of [...chat.rows.values()]) {
        const changes = { ...(startMark && { startMark }), ...(height !== null && { height }), ...(data && { data }) };
        if (Object.keys(changes).length > 0) void store.save({ chatId, messageId, pageKey }, changes);
      }
    },

    /** From now on the pages of this chat wait for a click, or without an id those of every chat. */
    hold(chatId?: string): void {
      if (chatId === undefined) allHeld = true;
      else held.add(chatId);
    },

    isHeld: (chatId: string): boolean => allHeld || held.has(chatId),
  };
  return store;
}

export type LivePagesStore = ReturnType<typeof createLivePagesStore>;
