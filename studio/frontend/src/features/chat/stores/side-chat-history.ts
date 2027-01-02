// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import Dexie, { type EntityTable } from "dexie";
import { create } from "zustand";
import {
  BROWSER_ACCOUNT_KEY,
  SIDE_CHATS_DATABASE,
  accountTransitionPending,
  sameBrowserAccount,
} from "../../../lib/account-transition.ts";
import { sideChatFileSessions } from "../lib/side-chat.ts";

export type SideChatSession = {
  id: string;
  chat: string;
  title: string;
  customTitle?: string | null;
  updatedAt: number;
  /** Unset until loadSideChat reads it. */
  repo?: unknown;
  fileSessions?: string[];
  temporary?: boolean;
  /** Set on a copy of the main chat: the last message it was copied up to, or "" if that was still being written. */
  copyOf?: string;
};

type State = {
  sessions: SideChatSession[];
  open: Record<string, string>;
  ready: boolean;
};

const MAX_PER_CHAT = 10;
const MAX_SESSIONS = 200;
// localStorage only: about 5M characters for the whole app.
const MAX_SAVED_CHARS = 1_000_000;
const MAX_TOTAL_CHARS = 2_000_000;

export function storedSideChats(
  state: Pick<State, "sessions">,
): Pick<State, "sessions"> {
  let left = MAX_TOTAL_CHARS;
  return {
    sessions: state.sessions.filter((session) => {
      if (session.temporary) return false;
      const size = JSON.stringify(session.repo ?? null).length;
      if (size > Math.min(left, MAX_SAVED_CHARS)) return false;
      left -= size;
      return true;
    }),
  };
}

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

const OPEN_KEY = "unsloth_side_chat_tabs";

function readOpen(): Record<string, string> {
  try {
    const parsed: unknown = JSON.parse(
      globalThis.sessionStorage?.getItem(OPEN_KEY) ?? "{}",
    );
    return parsed && typeof parsed === "object"
      ? (parsed as Record<string, string>)
      : {};
  } catch {
    return {};
  }
}

const HISTORY_KEY = "unsloth_side_chat_history";
const OPEN_DATABASE_TURNS = 20;

export const useSideChatHistory = create<State>()(() => ({
  sessions: [],
  open: readOpen(),
  ready: false,
}));

type Database = Dexie & {
  sessions: EntityTable<Omit<SideChatSession, "repo">, "id">;
  repos: EntityTable<{ id: string; repo: string }, "id">;
};
const database = new Dexie(SIDE_CHATS_DATABASE) as Database;
database.version(1).stores({ sessions: "id", repos: "id" });

const channel =
  typeof BroadcastChannel === "undefined"
    ? null
    : new BroadcastChannel(SIDE_CHATS_DATABASE);
// Node's channel hangs a test run unless unref'd.
(channel as { unref?: () => void } | null)?.unref?.();

const inDatabase = new Map<string, SideChatSession>();
// Deleted here, not yet in the database; messages read first, for Undo.
const undoable = new Map<string, { session: SideChatSession }>();
let connected = false;
let leaving = false;
let received: SideChatSession[] | undefined;
let keptLocally: string | null = null;

type Backup = { sessions: SideChatSession[]; gone: string[] };
let waiting: Backup = { sessions: [], gone: [] };

function readLocal(key = HISTORY_KEY): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

const account = readLocal(BROWSER_ACCOUNT_KEY);
const accountSwitched = () =>
  accountTransitionPending() || !sameBrowserAccount(account);

function parseLocal(raw: string | null): Backup {
  try {
    return { sessions: [], gone: [], ...JSON.parse(raw ?? "null")?.state };
  } catch {
    return { sessions: [], gone: [] };
  }
}

function unsavedSideChats(): SideChatSession[] {
  return useSideChatHistory
    .getState()
    .sessions.filter(
      (session) => !session.temporary && inDatabase.get(session.id) !== session,
    );
}

const outdated = ({ id, updatedAt }: SideChatSession) =>
  (inDatabase.get(id)?.updatedAt ?? updatedAt) > updatedAt;

const waitingIds = () =>
  waiting.sessions.flatMap((session) => (outdated(session) ? [] : [session.id]));

function deletedSideChats(): string[] {
  const kept = new Set([
    ...waitingIds(),
    ...useSideChatHistory
      .getState()
      .sessions.flatMap(({ id, temporary }) => (temporary ? [] : [id])),
  ]);
  return [...inDatabase.keys()].filter((id) => !kept.has(id));
}

type Message = { id: string };
type Repo = { messages: { message: Message | string }[] };

const isWhole = ({ repo }: SideChatSession) =>
  !(repo as Partial<Repo> | undefined)?.messages?.some(
    ({ message }) => typeof message === "string",
  );

// Photos overflow localStorage: store saved messages as ids.
function withoutSaved(session: SideChatSession): SideChatSession {
  const repo = session.repo as Repo | undefined;
  const there = inDatabase.get(session.id)?.repo as Repo | undefined;
  if (!repo || !there) return session;
  const known = new Map(
    there.messages.map(({ message }) => [(message as Message).id, message]),
  );
  const messages = repo.messages.map((item) => {
    const { id } = item.message as Message;
    const saved = known.get(id);
    // Loaded side chats have new message objects.
    const same =
      saved !== undefined &&
      (saved === item.message ||
        JSON.stringify(saved) === JSON.stringify(item.message));
    return same ? { ...item, message: id } : item;
  });
  return { ...session, repo: { ...repo, messages } };
}

function withSaved(session: SideChatSession, saved: unknown): SideChatSession {
  if (!saved || isWhole(session))
    return { ...session, repo: session.repo ?? saved };
  const repo = session.repo as Repo;
  const there = saved as Repo;
  const known = new Map(
    there.messages.map(({ message }) => [(message as Message).id, message]),
  );
  const messages = repo.messages.map((item) => ({
    ...item,
    message: known.get(item.message as string) ?? item.message,
  }));
  return { ...session, repo: { ...repo, messages } };
}

function keepLocally(): void {
  const unsaved = unsavedSideChats();
  const ids = new Set(unsaved.map(({ id }) => id));
  const { sessions } = storedSideChats({
    sessions: [
      ...unsaved.map(withoutSaved),
      ...waiting.sessions.filter(({ id }) => !ids.has(id)),
    ],
  });
  const gone = [...new Set([...deletedSideChats(), ...waiting.gone])];
  try {
    if (accountSwitched()) return;
    if (sessions.length + gone.length > 0) {
      const value = JSON.stringify({ state: { sessions, gone }, version: 0 });
      localStorage.setItem(HISTORY_KEY, value);
      keptLocally = value;
    } else if (keptLocally !== null) {
      if (readLocal() === keptLocally) localStorage.removeItem(HISTORY_KEY);
      keptLocally = null;
    }
  } catch {
    // Storage full: these last this page; next save retries.
  }
}

function newestFirst(sessions: SideChatSession[]): SideChatSession[] {
  const ids = new Set<string>();
  return sessions
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .filter(({ id }) => !ids.has(id) && ids.add(id));
}

function receive(given: SideChatSession[]): void {
  // Showing an older version lets its next save replace the waiting one.
  const newer = new Set(waitingIds());
  const sessions = given.filter(
    (session) => !newer.has(session.id) || inDatabase.get(session.id) !== session,
  );
  received = sessions;
  useSideChatHistory.setState({ sessions });
}

function receiveSaved(rows: SideChatSession[], ids: string[]): void {
  const given = new Set(ids);
  // Next save applies deletions made during row reads.
  const deleted = new Set(deletedSideChats());
  const others = useSideChatHistory
    .getState()
    .sessions.filter(
      (session) => !given.has(session.id) || inDatabase.get(session.id) !== session,
    );
  for (const id of ids) inDatabase.delete(id);
  for (const row of rows) inDatabase.set(row.id, row);
  receive(
    newestFirst([...rows.filter(({ id }) => !deleted.has(id)), ...others]),
  );
}

async function fromBackup(session: SideChatSession): Promise<SideChatSession> {
  const row = inDatabase.get(session.id);
  if (!row || outdated(session)) return session;
  const repo = isWhole(session) ? row.repo : await readRepo(session.id);
  if (repo) inDatabase.set(session.id, { ...row, repo });
  return withSaved(session, repo);
}

async function receiveLocal(fromDatabase: boolean): Promise<void> {
  const raw = readLocal();
  keptLocally = raw;
  waiting = parseLocal(raw);
  const { gone } = waiting;
  let here = waiting.sessions;
  if (fromDatabase) {
    here = await Promise.all(here.map(fromBackup));
    if (readLocal() !== raw) return receiveLocal(true);
  }
  here = here.filter((session) => !outdated(session));
  waiting = {
    sessions: here.filter((session) => !isWhole(session)),
    gone: fromDatabase ? [] : gone,
  };
  const sessions = useSideChatHistory
    .getState()
    .sessions.filter(
      (session) => !gone.includes(session.id) || inDatabase.get(session.id) !== session,
    );
  receive(newestFirst([...here.filter(isWhole), ...sessions]));
  useSideChatHistory.setState({ ready: true });
}

async function readSaved(ids?: string[]): Promise<SideChatSession[]> {
  const rows = ids
    ? (await database.sessions.bulkGet(ids)).filter((row) => row !== undefined)
    : await database.sessions.toArray();
  const { open, sessions } = useSideChatHistory.getState();
  const wanted = new Set(Object.values(open));
  for (const { id, repo } of sessions) if (repo !== undefined) wanted.add(id);
  const repos = new Map(
    (
      await database.repos
        .bulkGet(rows.flatMap(({ id }) => (wanted.has(id) ? [id] : [])))
        .catch(() => [])
    ).map((found) => [found?.id, found?.repo]),
  );
  return rows.map((row) => {
    const repo = repos.get(row.id);
    return repo === undefined ? row : { ...row, repo: JSON.parse(repo) };
  });
}

const change = <T>(run: () => Promise<T>) =>
  database.transaction("rw", database.sessions, database.repos, () => {
    // Check inside: a write awaiting the switch would recreate the database.
    if (accountSwitched()) throw new Error("Another account signed in.");
    return run();
  });

// False if another window saved a newer version; it stays.
const put = (session: SideChatSession) =>
  change(async () => {
    const there = await database.sessions.get(session.id);
    if (there && there.updatedAt > session.updatedAt) return false;
    const { repo, ...row } = session;
    if (repo !== undefined) {
      row.fileSessions = sideChatFileSessions(repo);
      if (repo !== inDatabase.get(session.id)?.repo)
        await database.repos.put({
          id: session.id,
          repo: JSON.stringify(repo),
        });
    }
    await database.sessions.put(row);
    return true;
  });

const remove = (ids: string[]) =>
  change(async () => {
    await database.sessions.bulkDelete(ids);
    await database.repos.bulkDelete(ids);
  });

async function moveIn(): Promise<string[]> {
  const raw = readLocal();
  const { sessions, gone } = parseLocal(raw);
  if (sessions.length + gone.length > 0)
    await change(async () => {
      await remove(gone);
      for (const session of sessions) {
        const found = isWhole(session)
          ? undefined
          : await database.repos.get(session.id);
        const whole = withSaved(session, found && JSON.parse(found.repo));
        if (isWhole(whole)) await put(whole);
      }
    });
  if (raw !== null && readLocal() === raw) localStorage.removeItem(HISTORY_KEY);
  return [...gone, ...sessions.map(({ id }) => id)];
}

async function save(): Promise<void> {
  const changed: string[] = [];
  for (const id of deletedSideChats()) {
    const entry = undoable.get(id);
    if (entry && entry.session.repo === undefined)
      entry.session = { ...entry.session, repo: await readRepo(id) };
  }
  // Only now: Undo may be clicked during the reads.
  const gone = deletedSideChats();
  try {
    if (gone.length > 0) await remove(gone);
    for (const id of gone) {
      inDatabase.delete(id);
      undoable.delete(id);
    }
    changed.push(...gone);
  } catch {
    // Next save retries.
  }
  for (const session of unsavedSideChats()) {
    try {
      const { id } = session;
      const saved = await put(session);
      inDatabase.set(id, session);
      if (saved) changed.push(id);
      else receiveSaved(await readSaved([id]), [id]);
    } catch {
      // Next save retries.
    }
  }
  if (changed.length > 0) channel?.postMessage(changed);
  keepLocally();
}

async function load(): Promise<void> {
  // Not one timeout: a busy page hears the database late.
  let turns = OPEN_DATABASE_TURNS;
  const late = setInterval(() => {
    if (--turns === 0) void receiveLocal(false);
  }, 500);
  try {
    const recovered = await moveIn().catch(() => []);
    if (recovered.length > 0) channel?.postMessage(recovered);
    const rows = await readSaved();
    receiveSaved(
      rows,
      rows.map(({ id }) => id),
    );
    connected = true;
  } catch {
    // No database: use localStorage.
  }
  await receiveLocal(connected);
  clearInterval(late);
}

let loading: Promise<void> | null = load().then(() => {
  loading = null;
  if (connected) return save();
});
let writes: Promise<unknown> = loading;

function afterWrites(run: () => Promise<void>): void {
  writes = writes.then(run).catch(() => undefined);
}

useSideChatHistory.subscribe((state, previous) => {
  if (state.sessions === previous.sessions || state.sessions === received)
    return;
  if (!state.ready || accountTransitionPending()) return;
  if (!connected || leaving || loading) keepLocally();
  if (connected) afterWrites(save);
});

if (channel)
  channel.onmessage = ({ data }: MessageEvent<string[]>) =>
    afterWrites(async () => {
      if (connected) receiveSaved(await readSaved(data), data);
    });

// A stale list would erase other windows' side chats.
globalThis.addEventListener?.("storage", (event) => {
  const { sessions, ready } = useSideChatHistory.getState();
  if (event.key !== HISTORY_KEY || !ready) return;
  if (!connected) {
    keptLocally = readLocal();
    const { sessions: here, gone } = parseLocal(keptLocally);
    waiting = { sessions: here.filter((session) => !isWhole(session)), gone };
    receive(mergeSideChats(here.filter(isWhole), sessions));
    return;
  }
  afterWrites(async () => {
    const ids = await moveIn().catch(() => null);
    if (!ids) return receiveLocal(true);
    if (ids.length === 0) return;
    channel?.postMessage(ids);
    receiveSaved(await readSaved(ids), ids);
  });
});

// Page close can cut a database write short.
globalThis.addEventListener?.("pagehide", () => {
  leaving = true;
  if (connected) keepLocally();
});
globalThis.addEventListener?.("pageshow", () => {
  leaving = false;
});

useSideChatHistory.subscribe((state, previous) => {
  // Safari unmounts the page it leaves: keep its tabs.
  if (state.open === previous.open || leaving) return;
  try {
    globalThis.sessionStorage?.setItem(OPEN_KEY, JSON.stringify(state.open));
  } catch {
  }
});

export function newSideChatId(): string {
  return `side-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export function tabSideChatTemporary(tabId: string): boolean {
  const { open, sessions } = useSideChatHistory.getState();
  return sessions.some(
    (session) => session.id === open[tabId] && session.temporary === true,
  );
}

export function saveSideChat(given: SideChatSession): void {
  useSideChatHistory.setState((state) => {
    const before = state.sessions.find((entry) => entry.id === given.id);
    const session = {
      ...(before?.copyOf === undefined ? {} : { copyOf: before.copyOf }),
      ...given,
      ...(before?.temporary ? { temporary: true } : {}),
    };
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

export function clearSideChatMessages(tabId: string, clear: () => void): void {
  const id = useSideChatHistory.getState().open[tabId];
  if (!id) return clear();
  bindSideChatTab(tabId, null);
  try {
    clear();
  } catch (error) {
    bindSideChatTab(tabId, id);
    throw error;
  }
  deleteSideChat(id);
}

/** The copy of the main chat a tab shows, if that is what it shows. */
export function tabSideChatCopy(tabId: string): SideChatSession | undefined {
  const { open, sessions } = useSideChatHistory.getState();
  return sessions.find(({ id, copyOf }) => id === open[tabId] && copyOf !== undefined);
}

const lastShown = new Map<string, string>();

export function releaseSideChatTab(tabId: string): void {
  const sessionId = useSideChatHistory.getState().open[tabId];
  if (sessionId) lastShown.set(tabId, sessionId);
  else lastShown.delete(tabId);
  bindSideChatTab(tabId, null);
}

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

async function readRepo(id: string): Promise<unknown> {
  const found = await database.repos.get(id).catch(() => undefined);
  return found && JSON.parse(found.repo);
}

export async function loadSideChat(
  id: string,
): Promise<SideChatSession | undefined> {
  const find = () =>
    useSideChatHistory.getState().sessions.find((entry) => entry.id === id);
  if (find()?.repo !== undefined) return find();
  const repo = await readRepo(id);
  const session = find();
  if (!repo || !session || session.repo !== undefined) return session;
  const loaded = { ...session, repo };
  const row = inDatabase.get(id);
  if (row) inDatabase.set(id, row === session ? loaded : { ...row, repo });
  useSideChatHistory.setState(({ sessions }) => ({
    sessions: sessions.map((entry) => (entry === session ? loaded : entry)),
  }));
  return loaded;
}

function updateAll(
  update: (sessions: SideChatSession[]) => SideChatSession[],
): void {
  const run = () => {
    waiting = { ...waiting, sessions: update(waiting.sessions) };
    useSideChatHistory.setState(({ sessions }) => ({
      sessions: update(sessions),
    }));
  };
  run();
  void loading?.then(run);
}

export function adoptSideChats(from: string, to: string): void {
  if (from === to) return;
  updateAll((sessions) =>
    sessions.map((session) =>
      session.chat === from ? { ...session, chat: to } : session,
    ),
  );
}

export function deleteSideChat(id: string): () => void {
  const gone = useSideChatHistory
    .getState()
    .sessions.find((session) => session.id === id);
  const entry = gone && { session: gone };
  if (entry && gone.repo === undefined) undoable.set(id, entry);
  useSideChatHistory.setState((state) => ({
    sessions: state.sessions.filter((session) => session.id !== id),
  }));
  return () => {
    if (!entry) return;
    undoable.delete(id);
    useSideChatHistory.setState((state) =>
      state.sessions.some((session) => session.id === id)
        ? state
        : {
            sessions: [...state.sessions, entry.session].sort(
              (a, b) => b.updatedAt - a.updatedAt,
            ),
          },
    );
  };
}

export function forgetSideChats(chat: string): void {
  updateAll((sessions) => sessions.filter((session) => session.chat !== chat));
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
