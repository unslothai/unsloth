// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LivePageChanges, LivePageRow, LivePageSaveFailure } from "../api/live-pages-api";

export type LivePageId = { chatId: string; messageId: string; pageKey: string };
type LivePageSaveAnswer = LivePageRow | LivePageSaveFailure;

interface LivePagesStoreDeps {
  prepare: () => Promise<void>;
  read: (chatId: string, signal: AbortSignal) => Promise<LivePageRow[] | null>;
  save: (
    chatId: string,
    messageId: string,
    pageKey: string,
    changes: LivePageChanges,
    options: { signal?: AbortSignal; keepalive?: boolean },
  ) => Promise<LivePageSaveAnswer>;
  isLocal: (chatId: string) => boolean;
  setTimeout: (run: () => void, ms: number) => number;
  clearTimeout: (timer: number) => void;
}

const ANSWER_LIMIT_MS = 5000;

type Chat = {
  rows: Map<string, LivePageRow>;
  deleted: Set<string>;
  read: boolean;
  reading: Promise<boolean> | null;
  meanwhile: [LivePageId, LivePageChanges][];
};
type Waiting = {
  changes: LivePageChanges;
  answer: Promise<LivePageSaveAnswer>;
  settle: (answer: LivePageSaveAnswer) => void;
};
type Saving = {
  id: LivePageId;
  done: Promise<LivePageSaveAnswer>;
  pending: LivePageChanges | null;
  next: Waiting | null;
};

const rowKey = ({ messageId, pageKey }: Pick<LivePageId, "messageId" | "pageKey">) => `${messageId} ${pageKey}`;

export function createLivePagesStore({ prepare, read, save, isLocal, setTimeout, clearTimeout }: LivePagesStoreDeps) {
  const chats = new Map<string, Chat>();
  const saves = new Map<string, Saving>();
  /** What the server hasn't confirmed. Its value is the row's, and it goes along with the page's next save. */
  const unsaved = new Map<string, Set<keyof LivePageChanges>>();
  const failed = new Set<string>();
  const held = new Set<string>();
  const senders = new Set<(chatId: string) => void>();
  let allHeld = false;
  let prepared: Promise<void> | null = null;

  const chatOf = (chatId: string): Chat => {
    let chat = chats.get(chatId);
    if (!chat) {
      chat = { rows: new Map(), deleted: new Set(), read: false, reading: null, meanwhile: [] };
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

  const saveKey = (id: LivePageId) => `${id.chatId} ${rowKey(id)}`;

  const unsavedOf = (id: LivePageId): LivePageChanges => {
    const row = store.row(id);
    const fields = unsaved.get(saveKey(id));
    return row && fields ? Object.fromEntries([...fields].map((field) => [field, row[field]])) : {};
  };

  /** Without the mark: the page may have stopped answering since, and each start saves its own. */
  const withEarlier = (id: LivePageId, changes: LivePageChanges): LivePageChanges => {
    const earlier = unsavedOf(id);
    delete earlier.startMark;
    return { ...earlier, ...changes };
  };

  const confirm = (id: LivePageId, sent: LivePageChanges, answer: LivePageSaveAnswer): void => {
    if (typeof answer === "string") return;
    const row = store.row(id);
    const chat = chatOf(id.chatId);
    for (const field of Object.keys(sent) as (keyof LivePageChanges)[]) {
      if (sent[field] !== row?.[field]) continue;
      unsaved.get(saveKey(id))?.delete(field);
      if (chat.reading) chat.meanwhile.push([id, { [field]: sent[field] }]);
    }
  };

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

  const latest = ({ done, next }: Saving) => next?.answer ?? done;

  const readRows = async (chatId: string, chat: Chat): Promise<boolean> => {
    prepared ??= prepare();
    await prepared;
    await Promise.all([...saves.values()].filter(({ id }) => id.chatId === chatId).map(latest));
    chat.meanwhile = [];
    const rows = await limited((signal) => read(chatId, signal), null);
    chat.read = rows !== null;
    if (rows) {
      const kept = [...chat.rows.values()].map((row): [LivePageId, LivePageChanges] => {
        const id = { chatId, messageId: row.messageId, pageKey: row.pageKey };
        return [id, unsavedOf(id)];
      });
      chat.rows = new Map(rows.filter((row) => !chat.deleted.has(row.messageId)).map((row) => [rowKey(row), row]));
      for (const [id, changes] of kept) if (Object.keys(changes).length > 0) change(id, changes);
      for (const [id, changes] of chat.meanwhile) change(id, changes);
    }
    return chat.read;
  };

  const send = (key: string, id: LivePageId, changes: LivePageChanges, closing = false): Promise<LivePageSaveAnswer> => {
    const { chatId, messageId, pageKey } = id;
    const sent = withEarlier(id, changes);
    const request = closing
      ? save(chatId, messageId, pageKey, sent, { keepalive: true })
      : limited((signal) => save(chatId, messageId, pageKey, sent, { signal }), "noAnswer" as const);
    failed.delete(key);
    const saving: Saving = {
      id,
      pending: closing ? null : sent,
      next: null,
      done: request.then((answer) => {
        if (saves.get(key) !== saving) return answer;
        const { next } = saving;
        saves.delete(key);
        confirm(id, sent, answer);
        if (!next && typeof answer === "string") failed.add(key);
        if (typeof answer !== "string") change(id, { ...answer, ...unsavedOf(id), ...next?.changes });
        if (next) void send(key, id, next.changes).then(next.settle);
        return answer;
      }),
    };
    saves.set(key, saving);
    return saving.done;
  };

  const settlePage = async (id: LivePageId): Promise<void> => {
    const key = saveKey(id);
    const saving = saves.get(key);
    if (saving && typeof (await latest(saving)) !== "string") return;
    const changes = withEarlier(id, {});
    if (!Object.keys(changes).length) return;
    // A queued write already carries the failed fields. Wait once, not until a busy page goes idle.
    const retry = saves.get(key)?.done ?? store.save(id, changes);
    if (typeof (await retry) === "string" && store.row(id)) {
      throw new Error("Could not save page changes before copying the chat");
    }
  };

  const store = {
    isLocal,

    read(chatId: string): Promise<boolean> {
      if (isLocal(chatId)) return Promise.resolve(true);
      const chat = chatOf(chatId);
      chat.reading ??= readRows(chatId, chat).finally(() => {
        chat.reading = null;
      });
      return chat.reading;
    },

    isRead(chatId: string): boolean {
      const chat = chats.get(chatId);
      return isLocal(chatId) || Boolean(chat?.read && !chat.reading);
    },

    row(id: LivePageId): LivePageRow | undefined {
      return chats.get(id.chatId)?.rows.get(rowKey(id));
    },

    discard(chatId: string, messageIds: string[]): void {
      const chat = chats.get(chatId);
      if (!chat) return;
      for (const id of messageIds) chat.deleted.add(id);
      chat.meanwhile = chat.meanwhile.filter(([id]) => !chat.deleted.has(id.messageId));
      for (const [row, { messageId, pageKey }] of chat.rows) {
        if (!chat.deleted.has(messageId)) continue;
        const key = saveKey({ chatId, messageId, pageKey });
        saves.get(key)?.next?.settle("notSaved");
        saves.delete(key);
        unsaved.delete(key);
        failed.delete(key);
        chat.rows.delete(row);
      }
    },

    save(id: LivePageId, changes: LivePageChanges, closing = false): Promise<LivePageSaveAnswer> {
      const { chatId, messageId, pageKey } = id;
      if (chats.get(chatId)?.deleted.has(messageId)) return Promise.resolve("notSaved");
      const row = change(id, changes);
      if (isLocal(chatId)) return Promise.resolve(row);
      const chat = chatOf(chatId);
      if (chat.reading) chat.meanwhile.push([id, changes]);

      const key = saveKey(id);
      const fields = unsaved.get(key) ?? new Set<keyof LivePageChanges>();
      unsaved.set(key, fields);
      for (const field of Object.keys(changes) as (keyof LivePageChanges)[]) fields.add(field);
      // A cleared mark that isn't saved only costs a click, but it could hide one that another window set.
      if (changes.startMark === false) fields.delete("startMark");
      const running = saves.get(key);
      if (closing) {
        const next = running?.next;
        const sent = send(key, id, { ...next?.changes, ...changes }, true);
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

    flush(): void {
      for (const { id, pending, next } of [...saves.values()]) {
        if (pending || next) void store.save(id, { ...pending, ...next?.changes }, true);
      }
      for (const [chatId, { rows }] of chats) {
        for (const { messageId, pageKey } of [...rows.values()]) {
          const id = { chatId, messageId, pageKey };
          if (failed.has(saveKey(id))) void store.save(id, unsavedOf(id), true);
        }
      }
    },

    /** `send` saves at once what a page of that chat still holds back. */
    onSettle(send: (chatId: string) => void): void {
      senders.add(send);
    },

    async settle(chatId: string): Promise<void> {
      for (const send of senders) send(chatId);
      const pending = [];
      for (const { messageId, pageKey } of chats.get(chatId)?.rows.values() ?? []) {
        const id = { chatId, messageId, pageKey };
        const key = saveKey(id);
        if (saves.has(key) || failed.has(key)) pending.push(settlePage(id));
      }
      await Promise.all(pending);
    },

    async settleForExport(): Promise<Set<string>> {
      const errors = new Set<string>();
      await Promise.all([...chats.keys()].filter((id) => !isLocal(id)).map((id) =>
        store.settle(id).catch(() => errors.add(id)),
      ));
      return errors;
    },

    keep(chatId: string): void {
      const chat = chatOf(chatId);
      chat.read = true;
      for (const { messageId, pageKey, startMark, height, data } of [...chat.rows.values()]) {
        const changes = { ...(startMark && { startMark }), ...(height !== null && { height }), ...(data && { data }) };
        if (Object.keys(changes).length > 0) void store.save({ chatId, messageId, pageKey }, changes);
      }
    },

    hold(chatId?: string): void {
      if (chatId === undefined) allHeld = true;
      else held.add(chatId);
    },

    isHeld: (chatId: string): boolean => allHeld || held.has(chatId),
  };
  return store;
}

export type LivePagesStore = ReturnType<typeof createLivePagesStore>;
